use std::collections::VecDeque;

use crate::forward::ImageInput;

/// The `(start, length)` of each contiguous run of one placeholder id (an image,
/// or one frame pair of a video), in prompt order.  One run per image; the
/// engine rejects a call whose placeholder count does not match the images'
/// merged token count, so a mismatch surfaces as an error rather than as a
/// silent mis-splice.
pub(super) fn placeholder_runs(
    tokens: &[u32],
    images: &[ImageInput],
    placeholder_ids: &[Option<u64>],
) -> VecDeque<(usize, usize)> {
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
        assert!(placeholder_runs(&[1, 2, 3], &[], &img).is_empty());
        // one run in the middle
        let r = placeholder_runs(&[1, 2, 2, 2, 3], &[image()], &img);
        assert_eq!(r, VecDeque::from([(1, 3)]));
        // two runs, in prompt order
        let r = placeholder_runs(&[2, 9, 2, 2, 9], &[image(), image()], &img);
        assert_eq!(r, VecDeque::from([(0, 1), (2, 2)]));
        // a run at the very end
        let r = placeholder_runs(&[9, 2, 2], &[image()], &img);
        assert_eq!(r, VecDeque::from([(1, 2)]));
        // no image token id: nothing to plan around
        assert!(placeholder_runs(&[1, 2, 3], &[image()], &[None, None]).is_empty());
        // image (2) and video (5) runs; a change of id ends a run even when
        // the two touch, and video frame pairs separated by text are separate
        let both = [Some(2), Some(5)];
        let r = placeholder_runs(&[2, 2, 5, 5, 9, 5, 5, 1], &[image(), image(), image()], &both);
        assert_eq!(r, VecDeque::from([(0, 2), (2, 2), (5, 2)]));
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
