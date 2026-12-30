//! Differential checks against simple scalar models. Excluded from release builds.
use super::*;
use crate::fusion::{Binary, Kernel, Plan, TensorExpr, Unary};
use numpy::ndarray::Array1;

pub fn check_pipeline(data: &[u8]) {
    let Some((&mode, bytes)) = data.split_first() else {
        return;
    };
    let mut base = Builder::new(mode & 1 != 0);
    let values: Vec<_> = bytes
        .iter()
        .map(|&b| {
            let value = (b != 255).then_some(i64::from(b as i8));
            base.push(value);
            value
        })
        .collect();
    let base = base.finish();
    let threshold = i64::from(mode as i8);
    let filtered = base.selected(&Selection::build(&base.0, |v| v >= threshold));
    let selected: Vec<_> = values
        .iter()
        .copied()
        .filter(|v| v.is_some_and(|x| x >= threshold))
        .collect();
    assert!(filtered.0.iter().eq(selected.iter().copied()));

    let mut expected = selected.clone();
    let i = bytes.len() % (expected.len() + 1);
    let replacement = (mode & 2 != 0).then_some(i64::MIN);
    let edited = filtered.0.edited(i, replacement);
    if i == expected.len() {
        expected.push(replacement);
    } else {
        expected[i] = replacement;
    }
    assert!(edited.iter().eq(expected.iter().copied()));
    let sum = expected
        .iter()
        .flatten()
        .copied()
        .map(i128::from)
        .sum::<i128>();
    assert_eq!(edited.summary(false).sum, sum);
    assert_eq!(edited.summary(true).sum, sum);
    assert!(filtered.0.iter().eq(selected));
    assert!(base.0.iter().eq(values));

    // Model the unique-key join projection with gaps, misses and a null attribute.
    let mut attrs = Builder::new(false);
    let mut index = HashMap::new();
    for j in 0..16 {
        index.insert(2 * j as i64 - 16, vec![j]);
        attrs.push((j != 4).then_some(j as i64));
    }
    let Some(dense) = Dense::new(&index) else {
        panic!("dense dimension expected")
    };
    let result = dense.project(&edited, &attrs.finish().0);
    assert!(result.0.iter().eq(expected.into_iter().map(|v| match v {
        Some(k) if (-16..16).contains(&k) && k % 2 == 0 && k != -8 => Some((k + 16) / 2),
        _ => None,
    })));

    // A shared input node with both vector-width and scalar tails.
    let x = Array1::from_iter(bytes.iter().map(|&b| f64::from(b as i8)));
    let input = Arc::new(TensorExpr::Input(()));
    let abs = Arc::new(TensorExpr::One(Unary::Abs, input.clone()));
    let expr = TensorExpr::Two(Binary::Add, input, abs);
    let (plan, sources) = Plan::compile(&expr);
    assert_eq!(sources.len(), 1);
    let out = Kernel::new(&plan, &[x.view().into_dyn()]).eval();
    assert!(out.into_iter().eq(x.iter().map(|v| v + v.abs())));
}

#[test]
fn pipeline_boundaries() {
    for n in [0, 1, 63, 64, 65, 255, 256, 257, 65537] {
        for mode in [0, 1, 128, 131] {
            let data: Vec<u8> = std::iter::once(mode)
                .chain((0..n).map(|i| i as u8))
                .collect();
            check_pipeline(&data);
        }
    }
}

#[test]
fn concurrent_snapshot_refresh() {
    let mut builder = Builder::new(false);
    for x in 0..131073 {
        builder.push(Some(x));
    }
    let snapshot = builder.finish().0.edited(65536, Some(-1));
    let expected = (0..131073i128).sum::<i128>() - 65537;
    let barrier = std::sync::Barrier::new(4);
    std::thread::scope(|scope| {
        for worker in 0..4 {
            let (base, start) = (&snapshot, &barrier);
            scope.spawn(move || {
                start.wait();
                for _ in 0..8 {
                    assert_eq!(base.summary(false).sum, expected);
                    let copy = base.edited(0, Some(worker));
                    assert_eq!(copy.summary(true).sum, expected + i128::from(worker));
                    assert_eq!(base.summary(true).sum, expected);
                }
            });
        }
    });
}
