use std::collections::VecDeque;

use crate::runner::ImageInput;

/// Mistral row-wise image placeholders: each image is `rows` rows of `cols`
/// `[IMG]` tokens followed by `[IMG_BREAK]`, with `[IMG_END]` ending the last
/// row.  `merge` is the spatial merge size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct MistralRows {
    pub image_token: u32,
    pub break_token: u32,
    pub end_token: u32,
    pub merge: usize,
}

/// The `(start, length)` of each placeholder span (an image, or one frame
/// pair of a video), in prompt order.  One span per image; the engine rejects
/// a call whose placeholder count does not match the images' merged token
/// count, so a mismatch surfaces as an error rather than as a silent
/// mis-splice.
///
/// With `mistral = None` (Qwen4/Inkling) a span is one contiguous run of one
/// placeholder id, exactly as before.  With `Some` (NemoChonk) one image is one
/// span of `rows * (cols + 1)` tokens matching the `[IMG] ... [IMG_BREAK] ...
/// [IMG_END]` layout from the image's grid, so the scheduler never splits it.
pub(super) fn placeholder_runs(
    tokens: &[u32],
    images: &[ImageInput],
    placeholder_ids: &[Option<u64>],
    mistral: Option<MistralRows>,
) -> VecDeque<(usize, usize)> {
    if let Some(layout) = mistral {
        return mistral_placeholder_runs(tokens, images, layout);
    }
    let mut runs = VecDeque::new();
    if images.is_empty() {
        return runs;
    }
    let is_ph = |t: u32| placeholder_ids.contains(&Some(t as u64));
    let mut start: Option<usize> = None;
    for (i, &t) in tokens.iter().enumerate() {
        if let Some(s) = start {
            if t == tokens[s] {
                continue;
            }
            runs.push_back((s, i - s));
            start = None;
        }
        if is_ph(t) {
            start = Some(i);
        }
    }
    if let Some(s) = start {
        runs.push_back((s, tokens.len() - s));
    }
    runs
}

fn mistral_placeholder_runs(
    tokens: &[u32],
    images: &[ImageInput],
    layout: MistralRows,
) -> VecDeque<(usize, usize)> {
    let mut runs = VecDeque::new();
    if images.is_empty() {
        return runs;
    }
    let merge = layout.merge.max(1);
    let mut cursor = 0usize;
    for img in images {
        let t = img.grid[0] as usize;
        let h = img.grid[1] as usize;
        let w = img.grid[2] as usize;
        if t != 1 || h == 0 || w == 0 || !h.is_multiple_of(merge) || !w.is_multiple_of(merge) {
            return VecDeque::new();
        }
        let rows = h / merge;
        let cols = w / merge;
        let span = rows * (cols + 1);
        let Some(start) = tokens[cursor..]
            .iter()
            .position(|&x| x == layout.image_token)
            .map(|p| p + cursor)
        else {
            return VecDeque::new();
        };
        if start + span > tokens.len() {
            return VecDeque::new();
        }
        let mut at = start;
        for row in 0..rows {
            for _ in 0..cols {
                if tokens[at] != layout.image_token {
                    return VecDeque::new();
                }
                at += 1;
            }
            let term = if row + 1 == rows { layout.end_token } else { layout.break_token };
            if tokens[at] != term {
                return VecDeque::new();
            }
            at += 1;
        }
        debug_assert_eq!(at, start + span);
        runs.push_back((start, span));
        cursor = start + span;
    }
    runs
}

/// Grow or shrink a chunk so that it does not split a placeholder run.
///
/// `off` is how much of the prompt has been consumed, `want` the chunk the
/// planner would like and `limit` the rows it may use.  Returns 0 when the next
/// run cannot fit in what is left, in which case the sequence waits a step.
pub(super) fn adjust_for_runs(
    runs: &VecDeque<(usize, usize)>,
    off: usize,
    want: usize,
    limit: usize,
) -> usize {
    if runs.is_empty() {
        return want;
    }
    let end = off + want;
    for &(s, l) in runs.iter() {
        if s >= end {
            break;
        }
        if s + l <= off {
            continue; // already consumed; cannot happen, but be explicit
        }
        if s >= off {
            // The run starts inside this chunk: take all of it, or stop before it.
            let whole = s + l - off;
            return if whole <= limit { whole } else { s - off };
        }
        // The run started before this chunk, which the planner never does.
        let need = s + l - off;
        return need.min(limit);
    }
    want
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image() -> ImageInput {
        ImageInput {
            pixel_values: Vec::new(),
            grid: [1, 2, 2],
        }
    }

    #[test]
    fn placeholder_runs_are_contiguous_and_ordered() {
        // no images: nothing to plan around
        let img = [Some(2), None];
        assert!(placeholder_runs(&[1, 2, 3], &[], &img, None).is_empty());
        // one run in the middle
        let r = placeholder_runs(&[1, 2, 2, 2, 3], &[image()], &img, None);
        assert_eq!(r, VecDeque::from([(1, 3)]));
        // two runs, in prompt order
        let r = placeholder_runs(&[2, 9, 2, 2, 9], &[image(), image()], &img, None);
        assert_eq!(r, VecDeque::from([(0, 1), (2, 2)]));
        // a run at the very end
        let r = placeholder_runs(&[9, 2, 2], &[image()], &img, None);
        assert_eq!(r, VecDeque::from([(1, 2)]));
        // no image token id: nothing to plan around
        assert!(placeholder_runs(&[1, 2, 3], &[image()], &[None, None], None).is_empty());
        // image (2) and video (5) runs; a change of id ends a run even when
        // the two touch, and video frame pairs separated by text are separate
        let both = [Some(2), Some(5)];
        let r = placeholder_runs(&[2, 2, 5, 5, 9, 5, 5, 1], &[image(), image(), image()], &both, None);
        assert_eq!(r, VecDeque::from([(0, 2), (2, 2), (5, 2)]));
    }

    #[test]
    fn mistral_rows_group_one_image_into_one_span() {
        let layout = MistralRows { image_token: 10, break_token: 12, end_token: 13, merge: 2 };
        let img = |grid: [u32; 3]| ImageInput { pixel_values: Vec::new(), grid };
        // one 2x2-merged-cell image (grid [1,4,4] -> 2 rows x 2 cols):
        // [IMG IMG BRK IMG IMG END]
        let tokens = [7, 10, 10, 12, 10, 10, 13, 8];
        let r = placeholder_runs(&tokens, &[img([1, 4, 4])], &[Some(10)], Some(layout));
        assert_eq!(r, VecDeque::from([(1, 6)]));
        // two adjacent images, the second wider (grid [1,2,6] -> 1 row x 3 cols)
        let tokens = [10, 10, 12, 10, 10, 13, 10, 10, 10, 13, 7];
        let r = placeholder_runs(
            &tokens,
            &[img([1, 4, 4]), img([1, 2, 6])],
            &[Some(10)],
            Some(layout),
        );
        assert_eq!(r, VecDeque::from([(0, 6), (6, 4)]));
        // grid does not match the token layout: no spans (submit rejects on count)
        let bad = [10, 10, 13, 7];
        assert!(placeholder_runs(&bad, &[img([1, 4, 4])], &[Some(10)], Some(layout)).is_empty());
        let bad_term = [10, 10, 13, 10, 10, 13, 7];
        assert!(placeholder_runs(&bad_term, &[img([1, 4, 4])], &[Some(10)], Some(layout)).is_empty());
        // odd grid is rejected too
        assert!(placeholder_runs(&tokens, &[img([1, 3, 4])], &[Some(10)], Some(layout)).is_empty());
    }

    #[test]
    fn a_chunk_never_splits_a_placeholder_run() {
        // no runs: the chunk is whatever was asked for
        assert_eq!(adjust_for_runs(&VecDeque::new(), 0, 8, 16), 8);
        // the run fits: the chunk grows to swallow it whole
        let runs = VecDeque::from([(4, 6)]);
        assert_eq!(adjust_for_runs(&runs, 0, 8, 16), 10);
        // the run does not fit in the budget: stop before it
        let runs = VecDeque::from([(4, 6)]);
        assert_eq!(adjust_for_runs(&runs, 0, 8, 8), 4);
        // ... and if it starts at the offset, the sequence waits a step
        let runs = VecDeque::from([(0, 6)]);
        assert_eq!(adjust_for_runs(&runs, 0, 8, 4), 0);
        // the run is beyond the chunk: the chunk is unchanged
        let runs = VecDeque::from([(20, 4)]);
        assert_eq!(adjust_for_runs(&runs, 0, 8, 16), 8);
        // already consumed runs are skipped
        let runs = VecDeque::from([(0, 2), (6, 3)]);
        assert_eq!(adjust_for_runs(&runs, 4, 4, 16), 5);
    }
}
