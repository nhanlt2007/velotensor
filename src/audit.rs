//! Optional process-wide Rust allocation counters for isolated benchmark workers.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

struct Audit;
#[global_allocator]
static ALLOC: Audit = Audit;
static THRESHOLD: AtomicUsize = AtomicUsize::new(usize::MAX);
static BYTES: AtomicUsize = AtomicUsize::new(0);
fn record(n: usize) {
    if n >= THRESHOLD.load(Relaxed) {
        BYTES.fetch_add(n, Relaxed);
    }
}
// SAFETY: all operations forward unchanged to the system allocator. The
// accounting path uses only atomics and never allocates or takes a lock.
unsafe impl GlobalAlloc for Audit {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        record(l.size());
        // SAFETY: Forward the caller’s valid layout without modification.
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        record(l.size());
        // SAFETY: System provides zero initialization for this same layout.
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: The original System pointer and layout are passed through.
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        record(n);
        // SAFETY: The live System allocation, layout and requested size are unchanged.
        unsafe { System.realloc(p, l, n) }
    }
}
#[pyo3::pyfunction]
pub fn count_allocations(threshold: usize) -> usize {
    THRESHOLD.store(threshold, Relaxed);
    BYTES.swap(0, Relaxed)
}
