#![no_main]
use libfuzzer_sys::fuzz_target;

fuzz_target!(|bytes: &[u8]| {
    let Some((&mode, data)) = bytes.split_first() else {
        return;
    };
    let width = [1, 2, 4, 8][usize::from(mode & 3)];
    let xs: Vec<i64> = data
        .chunks(width)
        .map(|chunk| {
            let mut buf = [0; 8];
            buf[8 - chunk.len()..].copy_from_slice(chunk);
            i64::from_le_bytes(buf) >> (8 * (8 - chunk.len()))
        })
        .collect();
    vt::check_packed(&xs);
});
