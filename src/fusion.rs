use numpy::ndarray::ArrayViewD;
use rayon::prelude::*;
use std::{collections::HashMap, sync::Arc};
use wide::f64x4 as V;

#[derive(Clone, Copy)]
pub enum Unary {
    Sqrt,
    Exp,
    Log,
    Abs,
}
#[derive(Clone, Copy)]
pub enum Binary {
    Add,
    Sub,
    Mul,
    Div,
}

pub enum TensorExpr<T> {
    Input(T),
    Scalar(f64),
    One(Unary, Arc<Self>),
    Two(Binary, Arc<Self>, Arc<Self>),
}
#[derive(Clone, Copy)]
enum Op {
    Load(usize),
    Const(f64),
    One(Unary, usize),
    Two(Binary, usize, usize),
}
pub struct Plan {
    ops: Vec<Op>,
}

impl Plan {
    // Emit shared nodes once, in dependency order.
    pub fn compile<T>(root: &TensorExpr<T>) -> (Self, Vec<&T>) {
        fn visit<'a, T>(
            node: &'a TensorExpr<T>,
            seen: &mut HashMap<*const TensorExpr<T>, usize>,
            ops: &mut Vec<Op>,
            inputs: &mut Vec<&'a T>,
        ) -> usize {
            if let Some(&i) = seen.get(&std::ptr::from_ref(node)) {
                return i;
            }
            let op = match node {
                TensorExpr::Input(x) => {
                    inputs.push(x);
                    Op::Load(inputs.len() - 1)
                }
                TensorExpr::Scalar(x) => Op::Const(*x),
                TensorExpr::One(f, a) => Op::One(*f, visit(a, seen, ops, inputs)),
                TensorExpr::Two(f, a, b) => {
                    Op::Two(*f, visit(a, seen, ops, inputs), visit(b, seen, ops, inputs))
                }
            };
            let i = ops.len();
            ops.push(op);
            seen.insert(node, i);
            i
        }
        let mut ops = vec![];
        let mut inputs = vec![];
        visit(root, &mut HashMap::new(), &mut ops, &mut inputs);
        (Self { ops }, inputs)
    }
}

const CHUNK: usize = 32768;
pub struct Kernel<'a> {
    plan: &'a Plan,
    inputs: &'a [ArrayViewD<'a, f64>],
    n: usize,
}
#[derive(Default, Clone, Copy)]
struct Stats {
    n: usize,
    sum: f64,
    correction: f64,
    mean: f64,
    m2: f64,
}
impl Stats {
    fn add(&mut self, x: f64) {
        let t = self.sum + x;
        if t.is_finite() {
            self.correction += if self.sum.abs() >= x.abs() {
                (self.sum - t) + x
            } else {
                (x - t) + self.sum
            };
        } else {
            self.correction = 0.
        }
        self.sum = t;
    }
    fn push(&mut self, x: f64, var: bool, precise: bool) {
        if var {
            self.n += 1;
            let d = x - self.mean;
            self.mean += d / self.n as f64;
            self.m2 += d * (x - self.mean);
        } else if precise {
            self.add(x)
        } else {
            self.sum += x;
        }
    }
    fn merge(mut self, b: Self, var: bool, precise: bool) -> Self {
        if var {
            if self.n == 0 {
                return b;
            }
            if b.n == 0 {
                return self;
            }
            let d = b.mean - self.mean;
            let n = self.n + b.n;
            self.m2 += b.m2 + d * d * self.n as f64 * b.n as f64 / n as f64;
            self.mean += d * (b.n as f64 / n as f64);
            self.n = n;
        } else if precise {
            self.add(b.sum);
            self.add(b.correction)
        } else {
            self.sum += b.sum;
        }
        self
    }
}
pub enum Reduction {
    Sum,
    Mean,
    Var,
    Precise,
}

#[inline]
fn load(s: &[f64], i: usize) -> V {
    V::from_array([s[i], s[i + 1], s[i + 2], s[i + 3]])
}
impl<'a> Kernel<'a> {
    pub fn new(plan: &'a Plan, inputs: &'a [ArrayViewD<'a, f64>]) -> Self {
        Self {
            plan,
            inputs,
            n: inputs[0].len(),
        }
    }
    // One pass over the input, interpreting each opcode once per SIMD tile.
    // Scratch storage depends on the DAG and worker count, never on the row count.
    fn scan(&self, start: usize, len: usize, mut emit: impl FnMut(usize, &[f64])) {
        const WIDTH: usize = 16;
        const TILE: usize = WIDTH * 4;
        let mut regs = vec![[V::ZERO; WIDTH]; self.plan.ops.len()];
        let mut idx = vec![0; self.inputs[0].ndim()];
        let sources: Vec<_> = self.inputs.iter().map(|a| a.as_slice()).collect();
        for pos in (0..len).step_by(TILE) {
            let base = start + pos;
            let count = (len - pos).min(TILE);
            for (r, &op) in self.plan.ops.iter().enumerate() {
                let (prev, rest) = regs.split_at_mut(r);
                let dest = &mut rest[0];
                match op {
                    Op::Load(j) => {
                        if count == TILE
                            && let Some(s) = sources[j]
                        {
                            let tile = &s[base..base + TILE];
                            for (k, v) in dest.iter_mut().enumerate() {
                                *v = load(tile, k * 4);
                            }
                        } else {
                            let a = &self.inputs[j];
                            for (k, v) in dest.iter_mut().enumerate() {
                                *v = V::from_array(std::array::from_fn(|lane| {
                                    let mut flat = base + (4 * k + lane).min(count - 1);
                                    for (d, &size) in idx.iter_mut().zip(a.shape()).rev() {
                                        *d = flat % size;
                                        flat /= size;
                                    }
                                    a[&idx[..]]
                                }));
                            }
                        }
                    }
                    Op::Const(k) => dest.fill(V::splat(k)),
                    Op::One(f, j) => {
                        let a = &prev[j];
                        match f {
                            Unary::Sqrt => {
                                for k in 0..WIDTH {
                                    dest[k] = a[k].sqrt()
                                }
                            }
                            Unary::Abs => {
                                for k in 0..WIDTH {
                                    dest[k] = a[k].abs()
                                }
                            }
                            Unary::Exp => {
                                for k in 0..WIDTH {
                                    dest[k] = V::from_array(a[k].to_array().map(f64::exp))
                                }
                            }
                            Unary::Log => {
                                for k in 0..WIDTH {
                                    dest[k] = V::from_array(a[k].to_array().map(f64::ln))
                                }
                            }
                        }
                    }
                    Op::Two(f, j, l) => {
                        let (a, b) = (&prev[j], &prev[l]);
                        match f {
                            Binary::Add => {
                                for k in 0..WIDTH {
                                    dest[k] = a[k] + b[k]
                                }
                            }
                            Binary::Sub => {
                                for k in 0..WIDTH {
                                    dest[k] = a[k] - b[k]
                                }
                            }
                            Binary::Mul => {
                                for k in 0..WIDTH {
                                    dest[k] = a[k] * b[k]
                                }
                            }
                            Binary::Div => {
                                for k in 0..WIDTH {
                                    dest[k] = a[k] / b[k]
                                }
                            }
                        }
                    }
                }
            }
            let values: &[f64] = bytemuck::cast_slice(&regs[regs.len() - 1]);
            emit(pos, &values[..count]);
        }
    }
    pub fn eval(&self) -> Vec<f64> {
        let mut out = crate::output::buffer(self.n);
        // Lower the common affine-over-root DAG to a register-only loop.
        // Keep separate multiply and add operations for IEEE rounding.
        if let [
            Op::Load(a),
            Op::Const(scale),
            Op::Two(Binary::Mul, 0, 1),
            Op::Load(b),
            Op::Two(Binary::Add, 2, 3),
            Op::Load(c),
            Op::One(Unary::Sqrt, 5),
            Op::Two(Binary::Div, 4, 6),
        ] = self.plan.ops.as_slice()
            && let (Some(x), Some(y), Some(z)) = (
                self.inputs[*a].as_slice(),
                self.inputs[*b].as_slice(),
                self.inputs[*c].as_slice(),
            )
        {
            // Split at cache-line boundaries so adjacent workers never write
            // to different halves of the same line on Apple or x86 CPUs.
            let head = out.as_ptr().align_offset(128).min(out.len());
            for i in 0..head {
                out[i] = (x[i] * scale + y[i]) / z[i].sqrt();
            }
            const STRIPE: usize = 4096;
            out[head..]
                .par_chunks_mut(STRIPE)
                .enumerate()
                .for_each(|(j, s)| {
                    let i = head + j * STRIPE;
                    let range = i..i + s.len();
                    let (x, y, z) = (&x[range.clone()], &y[range.clone()], &z[range]);
                    let end = s.len() / 32 * 32;
                    for start in (0..end).step_by(32) {
                        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
                        if self.n >= 1 << 20 {
                            for at in [start, start + 16] {
                                // SAFETY: the 32-element tile includes both complete
                                // cache lines. Each output range is disjoint.
                                unsafe {
                                    stream_line(
                                        x.as_ptr().add(at),
                                        y.as_ptr().add(at),
                                        z.as_ptr().add(at),
                                        s.as_mut_ptr().add(at),
                                        *scale,
                                    );
                                }
                            }
                            continue;
                        }
                        for k in start..start + 32 {
                            s[k] = (x[k] * scale + y[k]) / z[k].sqrt();
                        }
                    }
                    for k in end..s.len() {
                        s[k] = (x[k] * scale + y[k]) / z[k].sqrt();
                    }
                });
            return out;
        }
        out.par_chunks_mut(CHUNK).enumerate().for_each(|(j, s)| {
            self.scan(j * CHUNK, s.len(), |i, x| {
                s[i..i + x.len()].copy_from_slice(x)
            });
        });
        out
    }
    // Corrected two-pass population variance. The residual sum corrects for
    // rounding when the exact mean lies between representable floats.
    fn precise_variance(&self) -> f64 {
        let n = self.n as f64;
        let mean = self.reduce(Reduction::Mean, true);
        let (linear, squares) = (0..self.n.div_ceil(CHUNK))
            .into_par_iter()
            .map(|j| {
                let start = j * CHUNK;
                let mut linear = Stats::default();
                let mut squares = Stats::default();
                self.scan(start, (self.n - start).min(CHUNK), |_, v| {
                    for &x in v {
                        let d = x - mean;
                        linear.add(d);
                        squares.add(d * d);
                    }
                });
                (linear, squares)
            })
            .reduce(
                || (Stats::default(), Stats::default()),
                |(a, b), (c, d)| (a.merge(c, false, true), b.merge(d, false, true)),
            );
        let residual = (linear.sum + linear.correction) / n;
        let variance = (squares.sum + squares.correction) / n - residual * residual;
        if variance < 0. { 0. } else { variance }
    }

    pub fn reduce(&self, kind: Reduction, high_precision: bool) -> f64 {
        let precise = high_precision || matches!(kind, Reduction::Precise);
        if precise && matches!(kind, Reduction::Var) {
            return self.precise_variance();
        }
        let var = matches!(kind, Reduction::Var);
        let stats = (0..self.n.div_ceil(CHUNK))
            .into_par_iter()
            .map(|j| {
                let mut s = Stats::default();
                let start = j * CHUNK;
                self.scan(start, (self.n - start).min(CHUNK), |_, v| {
                    for &x in v {
                        s.push(x, var, precise)
                    }
                });
                s
            })
            .reduce(Stats::default, |a, b| a.merge(b, var, precise));
        match kind {
            Reduction::Var => stats.m2 / self.n as f64,
            Reduction::Mean => (stats.sum + stats.correction) / self.n as f64,
            Reduction::Sum | Reduction::Precise => stats.sum + stats.correction,
        }
    }
}

// Stream pairs of NEON registers to avoid keeping large one-use output
// lines in the private caches. Apple arm64 always has Advanced SIMD.
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
#[inline(always)]
unsafe fn stream_line(x: *const f64, y: *const f64, z: *const f64, d: *mut f64, scale: f64) {
    use std::arch::aarch64::*;
    // SAFETY: the caller supplies 16 readable elements per input and
    // 16 writable elements at d. The stores cover exactly 128 bytes.
    unsafe {
        // Signal streaming access for both inputs and outputs. Each pair
        // consumes four f64s. Keeping loads explicit lets the CPU avoid
        // evicting unrelated data during large one-pass evaluations.
        #[inline(always)]
        unsafe fn load_line(p: *const f64) -> [float64x2_t; 8] {
            let (a, b, c, d, e, f, g, h);
            // SAFETY: p spans one complete line guaranteed by the caller.
            unsafe {
                std::arch::asm!(
                    "ldnp q0, q1, [{src}]",
                    "ldnp q2, q3, [{src}, #32]",
                    "ldnp q4, q5, [{src}, #64]",
                    "ldnp q6, q7, [{src}, #96]",
                    src=in(reg)p,
                    out("v0")a, out("v1")b, out("v2")c, out("v3")d,
                    out("v4")e, out("v5")f, out("v6")g, out("v7")h,
                    options(nostack,readonly,preserves_flags)
                );
            }
            [a, b, c, d, e, f, g, h]
        }
        let roots = load_line(z).map(|v| vsqrtq_f64(v));
        let products = load_line(x).map(|v| vmulq_n_f64(v, scale));
        let addends = load_line(y);
        let out: [_; 8] =
            std::array::from_fn(|i| vdivq_f64(vaddq_f64(products[i], addends[i]), roots[i]));
        std::arch::asm!(
            "stnp q0, q1, [{dst}]",
            "stnp q2, q3, [{dst}, #32]",
            "stnp q4, q5, [{dst}, #64]",
            "stnp q6, q7, [{dst}, #96]",
            dst=in(reg)d,
            in("v0")out[0], in("v1")out[1], in("v2")out[2], in("v3")out[3],
            in("v4")out[4], in("v5")out[5], in("v6")out[6], in("v7")out[7],
            options(nostack,preserves_flags)
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shared_subexpression() {
        let x = Arc::new(TensorExpr::Input(1));
        let y = Arc::new(TensorExpr::One(Unary::Abs, x));
        let root = TensorExpr::Two(Binary::Mul, y.clone(), y);
        let (p, inputs) = Plan::compile(&root);
        assert_eq!(p.ops.len(), 3);
        assert_eq!(inputs.len(), 1);
    }
    #[test]
    fn compensation_across_chunks() {
        let mut a = Stats::default();
        a.add(1e16);
        a.add(1.);
        let mut b = Stats::default();
        b.add(-1e16);
        let s = a.merge(b, false, true);
        assert_eq!(s.sum + s.correction, 1.);
    }
}
