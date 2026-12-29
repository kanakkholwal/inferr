//! Host-side helpers for sliding-window KV rings, where position `p` lives in slot `p % cap`.

use std::ops::Range;

/// Copies the rows of positions `live` from a ring of `old_cap` slots into a fresh ring of
/// `new_cap` slots (`row` elements per slot). Other slots are zero.
pub fn remap<T: Copy + Default>(
    src: &[T],
    old_cap: usize,
    new_cap: usize,
    row: usize,
    live: Range<usize>,
) -> Vec<T> {
    let mut dst = vec![T::default(); new_cap * row];
    for p in live {
        let (a, b) = ((p % old_cap) * row, (p % new_cap) * row);
        dst[b..b + row].copy_from_slice(&src[a..a + row]);
    }
    dst
}

/// Positions a window of `window` keys still needs when the next token is at `pos`.
pub fn live(pos: usize, window: usize) -> Range<usize> {
    pos.saturating_sub(window)..pos
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fills a ring the way the kernels do: each position writes its own slot, latest wins.
    fn ring(cap: usize, row: usize, upto: usize) -> Vec<u32> {
        let mut r = vec![0u32; cap * row];
        for p in 0..upto {
            for i in 0..row {
                r[(p % cap) * row + i] = (p * 10 + i) as u32 + 1;
            }
        }
        r
    }

    #[test]
    fn remap_keeps_every_live_position() {
        let (old, new, row, pos, window) = (5, 9, 3, 23, 4);
        let src = ring(old, row, pos);
        let dst = remap(&src, old, new, row, live(pos, window));
        for p in live(pos, window) {
            let b = (p % new) * row;
            assert_eq!(
                &dst[b..b + row],
                &[
                    (p * 10) as u32 + 1,
                    (p * 10 + 1) as u32 + 1,
                    (p * 10 + 2) as u32 + 1
                ]
            );
        }
    }

    #[test]
    fn remap_same_cap_is_identity_on_live_rows() {
        let src = ring(8, 2, 30);
        let dst = remap(&src, 8, 8, 2, live(30, 8));
        assert_eq!(src, dst);
    }

    #[test]
    fn live_window_clamps_at_start() {
        assert_eq!(live(3, 8), 0..3);
        assert_eq!(live(20, 8), 12..20);
    }
}
