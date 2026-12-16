// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

//! Parallelism abstraction shared by the preprocessing and postprocessing code.
//!
//! On native targets this module re-exports the [`rayon`] prelude, so the hot loops run
//! across all available cores, and adds a few native-only helpers. On
//! `wasm32-unknown-unknown` there are no OS threads and `rayon` cannot be built,
//! so the module instead provides drop-in sequential shims with the same method
//! names (`into_par_iter`, `par_chunks_mut`, `for_each_with`). This lets the
//! shared image pipeline compile for the browser without sprinkling `cfg`
//! attributes across every call site.

#[cfg(not(target_arch = "wasm32"))]
pub use rayon::prelude::{
    IndexedParallelIterator, IntoParallelIterator, ParallelIterator, ParallelSliceMut,
};

#[cfg(target_arch = "wasm32")]
pub use shim::{IntoParallelIterator, ParallelIterator, ParallelSliceMut};

/// `f` of every item, inline for a single item without waking the thread pool, and across the
/// cores otherwise.
#[cfg(not(target_arch = "wasm32"))]
pub fn map_each<T: Send, U: Send>(items: Vec<T>, f: impl Fn(T) -> U + Sync + Send) -> Vec<U> {
    if items.len() == 1 {
        items.into_iter().map(f).collect()
    } else {
        items.into_par_iter().map(f).collect()
    }
}

/// Lay `srcs` end to end in `dst`, copying them in parallel when they all have the same length.
#[cfg(not(target_arch = "wasm32"))]
pub fn copy_concat<T: Copy + Send + Sync>(dst: &mut [T], srcs: &[&[T]]) {
    match srcs.first() {
        Some(first)
            if srcs.len() > 1
                && !first.is_empty()
                && srcs.iter().all(|s| s.len() == first.len()) =>
        {
            dst.par_chunks_mut(first.len())
                .zip(srcs)
                .for_each(|(d, s)| d.copy_from_slice(s));
        }
        _ => {
            let mut at = 0;
            for s in srcs {
                dst[at..at + s.len()].copy_from_slice(s);
                at += s.len();
            }
        }
    }
}

/// Sequential stand-ins for the small slice of the rayon prelude used by the
/// shared pipeline. Each method delegates to the equivalent `std` iterator, so
/// behavior is identical (just single-threaded).
#[cfg(target_arch = "wasm32")]
mod shim {
    /// Sequential analog of `rayon::iter::IntoParallelIterator`.
    pub trait IntoParallelIterator {
        /// Element type yielded by the iterator.
        type Item;
        /// Concrete sequential iterator returned by [`into_par_iter`].
        type Iter: Iterator<Item = Self::Item>;
        /// Convert into a sequential iterator (mirrors rayon's `into_par_iter`).
        fn into_par_iter(self) -> Self::Iter;
    }

    impl<T: IntoIterator> IntoParallelIterator for T {
        type Item = T::Item;
        type Iter = T::IntoIter;
        fn into_par_iter(self) -> Self::Iter {
            self.into_iter()
        }
    }

    /// Sequential analog of `rayon::slice::ParallelSliceMut` (the subset used
    /// here: chunked mutable iteration).
    pub trait ParallelSliceMut<T> {
        /// Mutable, non-overlapping chunks of length `chunk_size` (mirrors
        /// rayon's `par_chunks_mut`).
        fn par_chunks_mut(&mut self, chunk_size: usize) -> core::slice::ChunksMut<'_, T>;
    }

    impl<T> ParallelSliceMut<T> for [T] {
        fn par_chunks_mut(&mut self, chunk_size: usize) -> core::slice::ChunksMut<'_, T> {
            self.chunks_mut(chunk_size)
        }
    }

    /// Adds the rayon `for_each_with` adaptor to ordinary iterators. The seed is
    /// threaded through every call rather than cloned per worker, which is the
    /// correct single-threaded equivalent.
    pub trait ParallelIterator: Iterator + Sized {
        /// Run `op` for each item, passing a shared mutable seed value.
        fn for_each_with<S, F>(self, init: S, mut op: F)
        where
            F: FnMut(&mut S, Self::Item),
        {
            let mut init = init;
            for item in self {
                op(&mut init, item);
            }
        }
    }

    impl<I: Iterator> ParallelIterator for I {}
}
