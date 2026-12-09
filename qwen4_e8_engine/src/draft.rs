use crate::{is_stop, ngram_draft};
use serde::Serialize;

pub const ADAPTIVE_MAX_DEPTH: usize = 2;
const MAX_MATCH: usize = 6;
const PROBE_INTERVAL: u8 = 8;

#[derive(Default)]
struct Recent {
    hits: u8,
    samples: u32,
}

impl Recent {
    fn push(&mut self, hit: bool) {
        self.hits = (self.hits << 1) | u8::from(hit);
        self.samples = (self.samples + 1).min(u8::BITS);
    }

    fn at_least(&self, numerator: u32, denominator: u32) -> bool {
        self.hits.count_ones() * denominator >= self.samples * numerator
    }
}

#[derive(Default, Serialize)]
pub struct DraftTrace {
    ngram_strong: usize,
    ngram_fallback: usize,
    ngram_weak: usize,
    ngram_recent_misses: usize,
    no_draft: usize,
    mtp_d1_limit: usize,
    mtp_d1_warmup: usize,
    mtp_d1_first_weak: usize,
    mtp_d1_second_weak: usize,
    mtp_d2_probe: usize,
    mtp_d2_history: usize,
    pub mtp_disabled: usize,
}

#[derive(Default)]
pub struct AdaptiveDraft {
    mtp_first: Recent,
    mtp_second: Recent,
    ngram_first: Recent,
    since_second: u8,
    pub trace: DraftTrace,
}

impl AdaptiveDraft {
    pub fn ngram<'a>(
        &mut self,
        history: &'a [usize],
        limit: usize,
        mtp_active: bool,
    ) -> &'a [usize] {
        if !mtp_active {
            let draft = ngram_draft(history, limit);
            if draft.is_empty() {
                self.trace.no_draft += 1;
            } else {
                self.trace.ngram_fallback += 1;
            }
            return draft;
        }

        let Some(candidate) = find_match(history, limit) else {
            return &[];
        };
        if candidate.agreed.is_empty()
            || (candidate.order < 4 && (candidate.order < 3 || candidate.matches < 2))
        {
            self.trace.ngram_weak += 1;
            return &[];
        }
        // After repeated first-position misses, require stronger evidence to
        // displace MTP, but let an unambiguous long match recover the policy.
        if self.ngram_first.samples >= 4 && !self.ngram_first.at_least(1, 2) && candidate.order < 6
        {
            self.trace.ngram_recent_misses += 1;
            return &[];
        }
        self.trace.ngram_strong += 1;
        if candidate.matches == 1 && candidate.order < 5 {
            &candidate.agreed[..1]
        } else {
            candidate.agreed
        }
    }

    pub fn mtp_depth(&mut self, limit: usize) -> usize {
        debug_assert!(limit > 0);
        if limit < ADAPTIVE_MAX_DEPTH {
            self.trace.mtp_d1_limit += 1;
        } else if self.mtp_first.samples < 4 {
            self.trace.mtp_d1_warmup += 1;
        } else if !self.mtp_first.at_least(3, 5) {
            self.trace.mtp_d1_first_weak += 1;
        } else {
            self.since_second = self.since_second.saturating_add(1);
            // A ~20% dearer cycle needs ~0.32–0.36 extra committed tokens
            // at 1.6–1.8 tok/cycle. Use 3/8 as a conservative starting gate.
            if self.mtp_second.samples >= 3 && self.mtp_second.at_least(3, 8) {
                self.trace.mtp_d2_history += 1;
                return ADAPTIVE_MAX_DEPTH;
            }
            if self.mtp_second.samples < 3 || self.since_second >= PROBE_INTERVAL {
                self.trace.mtp_d2_probe += 1;
                return ADAPTIVE_MAX_DEPTH;
            }
            self.trace.mtp_d1_second_weak += 1;
        }
        1
    }

    pub fn observe_mtp(&mut self, proposed: usize, accepted: usize) {
        debug_assert!(proposed > 0 && accepted <= proposed);
        self.mtp_first.push(accepted >= 1);
        if proposed >= ADAPTIVE_MAX_DEPTH {
            // Measure P(both accepted), not P(second | first accepted).
            self.mtp_second.push(accepted >= ADAPTIVE_MAX_DEPTH);
            self.since_second = 0;
        }
    }

    pub fn observe_ngram(&mut self, accepted: usize) {
        self.ngram_first.push(accepted != 0);
    }
}

struct NgramMatch<'a> {
    order: usize,
    matches: usize,
    agreed: &'a [usize],
}

fn find_match(history: &[usize], limit: usize) -> Option<NgramMatch<'_>> {
    if limit == 0 {
        return None;
    }
    for order in (2..=MAX_MATCH.min(history.len().saturating_sub(1))).rev() {
        let suffix = &history[history.len() - order..];
        let mut matches = 0;
        let mut agreed: &[usize] = &[];
        for end in (order..history.len()).rev() {
            if &history[end - order..end] != suffix {
                continue;
            }
            let tail = &history[end..(end + limit).min(history.len())];
            let len = tail
                .iter()
                .position(|&t| is_stop(t))
                .map_or(tail.len(), |i| i + 1);
            let tail = &tail[..len];
            if matches == 0 {
                agreed = tail;
            } else {
                let common = agreed.iter().zip(tail).take_while(|(a, b)| a == b).count();
                agreed = &agreed[..common];
            }
            matches += 1;
            if agreed.is_empty() {
                break;
            }
        }
        if matches != 0 {
            return Some(NgramMatch {
                order,
                matches,
                agreed,
            });
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::STOP_TOKENS;

    #[test]
    fn weak_or_conflicting_ngrams_do_not_preempt_mtp() {
        let mut policy = AdaptiveDraft::default();
        let weak = [1, 2, 9, 1, 2];
        assert!(policy.ngram(&weak, 2, true).is_empty());
        assert_eq!(policy.ngram(&weak, 1, false), [9]);

        let conflict = [1, 2, 3, 4, 8, 98, 1, 2, 3, 4, 9, 99, 1, 2, 3, 4];
        assert!(policy.ngram(&conflict, 2, true).is_empty());
        assert_eq!(policy.trace.ngram_weak, 2);
        assert_eq!(policy.trace.ngram_fallback, 1);
    }

    #[test]
    fn ngram_uses_only_the_agreed_prefix_and_never_drafts_past_stop() {
        let mut policy = AdaptiveDraft::default();
        let shared = [1, 2, 3, 8, 20, 98, 1, 2, 3, 8, 21, 99, 1, 2, 3];
        assert_eq!(policy.ngram(&shared, 2, true), [8]);
        let stop = STOP_TOKENS[0];
        let long = [1, 2, 3, 4, 5, 6, stop, 9, 0, 1, 2, 3, 4, 5, 6];
        assert_eq!(policy.ngram(&long, 2, true), [stop]);

        for _ in 0..4 {
            policy.observe_ngram(0);
        }
        assert!(policy.ngram(&shared, 2, true).is_empty());
        assert_eq!(policy.ngram(&long, 2, true), [stop]);
        assert_eq!(policy.trace.ngram_recent_misses, 1);
    }

    #[test]
    fn low_second_acceptance_limits_probes() {
        let mut policy = AdaptiveDraft::default();
        for _ in 0..4 {
            assert_eq!(policy.mtp_depth(2), 1);
            policy.observe_mtp(1, 1);
        }
        for _ in 0..3 {
            assert_eq!(policy.mtp_depth(2), 2);
            policy.observe_mtp(2, 1);
        }
        for _ in 1..PROBE_INTERVAL {
            assert_eq!(policy.mtp_depth(2), 1);
            policy.observe_mtp(1, 1);
        }
        assert_eq!(policy.mtp_depth(2), 2);
        assert_eq!(policy.trace.mtp_d2_probe, 4);
        assert_eq!(policy.trace.mtp_d1_second_weak, 7);
    }

    #[test]
    fn useful_second_step_still_depends_on_recent_first_and_room() {
        let mut policy = AdaptiveDraft::default();
        for _ in 0..4 {
            policy.observe_mtp(1, 1);
        }
        for kept in [2, 1, 2] {
            assert_eq!(policy.mtp_depth(2), 2);
            policy.observe_mtp(2, kept);
        }
        assert_eq!(policy.mtp_depth(1), 1);
        assert_eq!(policy.mtp_depth(2), 2);
        assert_eq!(policy.trace.mtp_d2_history, 1);

        for _ in 0..8 {
            policy.observe_mtp(1, 0);
        }
        assert_eq!(policy.mtp_depth(2), 1);
        assert_eq!(policy.trace.mtp_d1_first_weak, 1);
    }

    #[test]
    fn first_position_miss_counts_against_a_second_proposal() {
        let mut policy = AdaptiveDraft::default();
        for _ in 0..4 {
            policy.observe_mtp(1, 1);
        }
        for kept in [2, 0, 1] {
            assert_eq!(policy.mtp_depth(2), 2);
            policy.observe_mtp(2, kept);
        }
        // 1/3 batches accepted both, not 1/2 conditional on accepting the first.
        assert_eq!(policy.mtp_depth(2), 1);
        assert_eq!(policy.trace.mtp_d1_second_weak, 1);
    }
}
