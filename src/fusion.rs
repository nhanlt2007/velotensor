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
            #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
            if self.n >= 1 << 20 {
                // Separate complete tiles from the one global tail. A worker
                // gets a multiple of the cache line size on every iteration.
                let (tiles, tail) = out[head..].as_chunks_mut::<32>();
                let base = head + tiles.len() * 32;
                let scale = *scale;
                // Split the stream into 128 KiB output groups. Limit each
                // Rayon job to 4 groups so another worker can take a
                // delayed chunk without splitting a cache line.
                const GROUP: usize = 512;
                tiles
                    .par_chunks_mut(GROUP)
                    .with_max_len(4)
                    .enumerate()
                    .for_each(|(j, group)| {
                        let first = head + j * GROUP * 32;
                        for (k, tile) in group.iter_mut().enumerate() {
                            let i = first + k * 32;
                            // SAFETY: all inputs have the output length. Each
                            // tile owns two disjoint 16-element cache lines. The
                            // hint is bounded even in the final partial group.
                            unsafe {
                                // Every 8 KiB per input, request the three lines
                                // 2 KiB ahead in L2. No extra input reads on tails.
                                const AHEAD: usize = 256;
                                if k % 32 == 0 && i + AHEAD < self.n {
                                    std::arch::asm!(
                                        "prfm pldl2keep, [{x}]",
                                        "prfm pldl2keep, [{y}]",
                                        "prfm pldl2keep, [{z}]",
                                        x = in(reg) x.as_ptr().add(i + AHEAD),
                                        y = in(reg) y.as_ptr().add(i + AHEAD),
                                        z = in(reg) z.as_ptr().add(i + AHEAD),
                                        options(nostack, readonly, preserves_flags)
                                    );
                                }
                                for at in [0, 16] {
                                    stream_line(
                                        x.as_ptr().add(i + at),
                                        y.as_ptr().add(i + at),
                                        z.as_ptr().add(i + at),
                                        tile.as_mut_ptr().add(at),
                                        scale,
                                    );
                                }
                            }
                        }
                    });
                for (i, v) in tail.iter_mut().enumerate() {
                    *v = (x[base + i] * scale + y[base + i]) / z[base + i].sqrt();
                }
                return out;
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
    // Only retry on overflow. A power-of-two divisor leaves headroom for
    // every partial sum. Keep small terms unscaled to preserve subnormals
    // when large, opposite-signed terms cancel.
    #[cold]
    fn overflow_sum(&self, mean: bool) -> f64 {
        let scale = 2.0_f64.powi(self.n.ilog2() as i32 + 1);
        let mut lower = f64::INFINITY;
        let mut upper = f64::NEG_INFINITY;
        let mut large = Stats::default();
        let mut small = Stats::default();
        for start in (0..self.n).step_by(CHUNK) {
            self.scan(start, (self.n - start).min(CHUNK), |_, values| {
                for &x in values {
                    lower = lower.min(x);
                    upper = upper.max(x);
                    if x.abs() >= 1.0 {
                        large.add(x / scale);
                    } else {
                        small.add(x);
                    }
                }
            });
        }
        let hi = large.sum + large.correction;
        let lo = small.sum + small.correction;
        if mean {
            let n = self.n as f64;
            if !hi.is_finite() {
                return hi;
            }
            let q = hi / n;
            let remainder = (-q).mul_add(n, large.sum) + large.correction;
            let average = (q + remainder / n) * scale + lo / n;
            // A finite average is bounded by the sample extrema, including
            // constant inputs within one ulp of the format limit.
            average.max(lower).min(upper)
        } else {
            hi * scale + lo
        }
    }

    // Corrected two-pass population variance. The residual sum corrects for
    // rounding when the exact mean lies between representable floats.
    fn precise_variance(&self) -> f64 {
        let n = self.n as f64;
        let mean = self.reduce(Reduction::Mean, true);
        if !mean.is_finite() {
            return f64::NAN;
        }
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
        if !(squares.sum + squares.correction).is_finite() {
            // Sum of squares may overflow even for a representable variance.
            // Divide centered terms by a power of two >= sqrt(n) first.
            let scale = 2.0_f64.powi((self.n.ilog2() as i32 + 2) / 2);
            let mut scaled = Stats::default();
            let mut first = None;
            let mut constant = true;
            for start in (0..self.n).step_by(CHUNK) {
                self.scan(start, (self.n - start).min(CHUNK), |_, values| {
                    for &x in values {
                        constant &= *first.get_or_insert(x) == x;
                        let d = (x - mean) / scale;
                        scaled.add(d * d);
                    }
                });
            }
            if constant {
                return 0.;
            }
            let residual = (linear.sum + linear.correction) / n;
            if !scaled.sum.is_finite() || !residual.is_finite() {
                return f64::INFINITY;
            }
            return ((scaled.sum + scaled.correction) * (scale * scale / n) - residual * residual)
                .max(0.);
        }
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
        if var && !stats.m2.is_finite() {
            return self.precise_variance();
        }
        if !var && !(stats.sum + stats.correction).is_finite() {
            return self.overflow_sum(matches!(kind, Reduction::Mean));
        }
        match kind {
            Reduction::Var => stats.m2 / self.n as f64,
            Reduction::Mean => (stats.sum + stats.correction) / self.n as f64,
            Reduction::Sum | Reduction::Precise => stats.sum + stats.correction,
        }
    }
}

// Use paired non-temporal hints on both reads and writes for
// these one-pass streams. Apple arm64 always has Advanced SIMD.
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
#[inline(always)]
unsafe fn stream_line(x: *const f64, y: *const f64, z: *const f64, d: *mut f64, scale: f64) {
    use std::arch::aarch64::*;
    // SAFETY: the caller supplies 16 readable elements per input and
    // 16 writable elements at d. The stores cover exactly 128 bytes.
    unsafe {
        // Issue square roots first so independent product and add chains
        // can execute during their latency. Keep all lanes in registers.
        std::arch::asm!(
            "ldnp q0, q1, [{z}, #0]",
            "ldnp q2, q3, [{z}, #32]",
            "ldnp q4, q5, [{z}, #64]",
            "ldnp q6, q7, [{z}, #96]",
            "fsqrt v0.2d, v0.2d",
            "fsqrt v1.2d, v1.2d",
            "fsqrt v2.2d, v2.2d",
            "fsqrt v3.2d, v3.2d",
            "fsqrt v4.2d, v4.2d",
            "fsqrt v5.2d, v5.2d",
            "fsqrt v6.2d, v6.2d",
            "fsqrt v7.2d, v7.2d",
            "ldnp q8, q9, [{x}, #0]",
            "ldnp q10, q11, [{x}, #32]",
            "ldnp q12, q13, [{x}, #64]",
            "ldnp q14, q15, [{x}, #96]",
            "fmul v8.2d, v8.2d, v24.2d",
            "fmul v9.2d, v9.2d, v24.2d",
            "fmul v10.2d, v10.2d, v24.2d",
            "fmul v11.2d, v11.2d, v24.2d",
            "fmul v12.2d, v12.2d, v24.2d",
            "fmul v13.2d, v13.2d, v24.2d",
            "fmul v14.2d, v14.2d, v24.2d",
            "fmul v15.2d, v15.2d, v24.2d",
            "ldnp q16, q17, [{y}, #0]",
            "ldnp q18, q19, [{y}, #32]",
            "ldnp q20, q21, [{y}, #64]",
            "ldnp q22, q23, [{y}, #96]",
            "fadd v8.2d,v8.2d,v16.2d",
            "fadd v9.2d,v9.2d,v17.2d",
            "fadd v10.2d,v10.2d,v18.2d",
            "fadd v11.2d,v11.2d,v19.2d",
            "fadd v12.2d,v12.2d,v20.2d",
            "fadd v13.2d,v13.2d,v21.2d",
            "fadd v14.2d,v14.2d,v22.2d",
            "fadd v15.2d,v15.2d,v23.2d",
            "fdiv v8.2d,v8.2d,v0.2d",
            "fdiv v9.2d,v9.2d,v1.2d",
            "fdiv v10.2d,v10.2d,v2.2d",
            "fdiv v11.2d,v11.2d,v3.2d",
            "fdiv v12.2d,v12.2d,v4.2d",
            "fdiv v13.2d,v13.2d,v5.2d",
            "fdiv v14.2d,v14.2d,v6.2d",
            "fdiv v15.2d,v15.2d,v7.2d",
            "stnp q8,q9, [{d}, #0]",
            "stnp q10,q11, [{d}, #32]",
            "stnp q12,q13, [{d}, #64]",
            "stnp q14,q15, [{d}, #96]",
            x=in(reg)x,y=in(reg)y,z=in(reg)z,d=in(reg)d,
            in("v24")vdupq_n_f64(scale),out("v0")_,out("v1")_,out("v2")_,out("v3")_,out("v4")_,out("v5")_,out("v6")_,out("v7")_,
            out("v8")_,out("v9")_,out("v10")_,out("v11")_,out("v12")_,out("v13")_,out("v14")_,out("v15")_,
            out("v16")_,out("v17")_,out("v18")_,out("v19")_,out("v20")_,out("v21")_,out("v22")_,out("v23")_,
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
