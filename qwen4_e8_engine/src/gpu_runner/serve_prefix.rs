use super::{qsa::RamPrefix, GpuRunner};
use crate::loader::create_buffer;
use wgpu::BufferUsages as Usage;

/// One checkpoint tied to the KV buffers of a single GPU JSONL session.
pub(crate) struct PrefixCache {
    enabled: bool,
    recurrent: Option<wgpu::Buffer>,
    saved: Option<Checkpoint>,
}

struct Checkpoint {
    end: usize,
    // With MTP this includes token[end]; its embedding went into row end-1.
    tokens: Vec<usize>,
    mtp: bool,
    engram: [i64; 2],
    qsa: Option<RamPrefix>,
}

impl PrefixCache {
    pub(crate) fn new(enabled: bool) -> Self { Self { enabled, recurrent: None, saved: None } }

    pub(crate) fn invalidate(&mut self) { self.saved = None; }

    pub(crate) fn start(&mut self, rt: &mut GpuRunner, tokens: &[usize], end: usize, want_mtp: bool,
        allow_no_mtp: bool) -> Result<(usize, bool), String>
    {
        if let Some(saved) = &self.saved {
            let reused = matching_checkpoint(&saved.tokens, saved.end, saved.mtp, tokens);
            if reused != 0 && saved.mtp == want_mtp && match (&rt.qsa, saved.qsa) {
                (Some(qsa), Some(layout)) => qsa.can_reuse_ram_prefix(layout, end, want_mtp),
                (None, None) => true,
                _ => false,
            } {
                // finish() already parked both the GPU and host state here.
                return Ok((reused, want_mtp));
            }
        }
        self.invalidate();
        rt.reset_state();
        rt.admit_qsa(end, want_mtp, allow_no_mtp).map(|mtp| (0, mtp))
    }

    pub(crate) fn save(&mut self, rt: &GpuRunner, tokens: &[usize], end: usize, mtp: bool) {
        if !self.enabled || end == 0 || end != checkpoint_end(tokens.len(), rt.prefill_batch_limit())
            || self.saved.as_ref().is_some_and(|saved| saved.end >= end) { return; }
        let qsa = match &rt.qsa {
            Some(qsa) => match qsa.ram_prefix() {
                Some(layout) => Some(layout),
                None => return, // Never retain file-backed pages across responses.
            },
            None => None,
        };
        debug_assert_eq!(rt.mtp.as_ref().map_or(0, |draft| draft.next_pos), if mtp { end } else { 0 });
        let ids = &tokens[..end + usize::from(mtp)];
        let mut cached = self.saved.take().map_or_else(Vec::new, |saved| saved.tokens);
        cached.clear();
        if let Err(error) = cached.try_reserve_exact(ids.len()) {
            eprintln!("[Serve] Cannot save prefix token IDs: {error}");
            return;
        }
        cached.extend_from_slice(ids);

        if self.recurrent.is_none() {
            match create_buffer(&rt.device, "Serve prefix recurrent checkpoint", rt.linear_state_buf.size(), Usage::COPY_SRC | Usage::COPY_DST) {
                Ok(buffer) => self.recurrent = Some(buffer),
                Err(error) => {
                    eprintln!("[Serve] Prefix cache disabled: {error}");
                    self.enabled = false;
                    return;
                }
            }
        }
        copy_recurrent(rt, &rt.linear_state_buf, self.recurrent.as_ref().unwrap());
        self.saved = Some(Checkpoint { end, tokens: cached, mtp, engram: rt.ple_prev_tokens, qsa });
    }

    pub(crate) fn finish(&mut self, rt: &mut GpuRunner, ok: bool) {
        if !ok {
            self.invalidate();
            if self.enabled { rt.reset_state(); }
            return;
        }
        let Some(saved) = &self.saved else { return; };
        let end = saved.end;
        let mtp_end = if saved.mtp { end } else { 0 };
        let valid = match (&mut rt.qsa, saved.qsa) {
            (Some(qsa), Some(layout)) => qsa.rewind_ram_prefix(layout, end, mtp_end),
            (None, None) => true,
            _ => false,
        };
        if !valid {
            self.invalidate();
            rt.reset_state();
            return;
        }
        if let Some(kv) = &mut rt.paged_kv { kv.truncate(end, mtp_end); }
        if let Some(mtp) = &mut rt.mtp { mtp.next_pos = mtp_end; }
        // Generation may have stopped in a speculative batch. Discard that
        // rollback and restore the confirmed prompt state, not the live tail.
        rt.pending_linear_snap = None;
        rt.ple_prev_tokens = saved.engram;
        copy_recurrent(rt, self.recurrent.as_ref().unwrap(), &rt.linear_state_buf);
    }
}

fn copy_recurrent(rt: &GpuRunner, src: &wgpu::Buffer, dst: &wgpu::Buffer) {
    let mut enc = rt.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(src, 0, dst, 0, rt.linear_state_buf.size());
    rt.queue.submit(Some(enc.finish()));
}

fn checkpoint_end(prompt_len: usize, width: usize) -> usize {
    // The head-bearing tail and any preceding short batch may have a different
    // width in an extended request. Keep only full headless blocks.
    prompt_len.saturating_sub(1) / width * width
}

fn matching_checkpoint(cached: &[usize], end: usize, mtp: bool, incoming: &[usize]) -> usize {
    let lcp = cached.iter().zip(incoming).take_while(|(a, b)| a == b).count();
    if end <= lcp.min(incoming.len().saturating_sub(1)) && (!mtp || end < lcp) { end } else { 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_does_not_include_partial_or_head_bearing_blocks() {
        assert_eq!(checkpoint_end(3076, 16), 3072);
        assert_eq!(checkpoint_end(3073, 16), 3072);
        assert_eq!(checkpoint_end(3072, 16), 3056);
        assert_eq!(checkpoint_end(17, 16), 16);
        assert_eq!(checkpoint_end(16, 16), 0);
        assert_eq!(checkpoint_end(5, 4), 4);
        assert_eq!(checkpoint_end(4, 4), 0);
        assert_eq!(checkpoint_end(0, 16), 0);
    }

    #[test]
    fn matching_checkpoint_reserves_a_final_token_and_checks_mtp_lookahead() {
        let old: Vec<_> = (0..17).collect();
        let mut new = old.clone();
        new.push(32);
        assert_eq!(matching_checkpoint(&old, 16, true, &new), 16);
        assert_eq!(matching_checkpoint(&old, 16, true, &old), 16);
        assert_eq!(matching_checkpoint(&old, 16, true, &old[..16]), 0);
        assert_eq!(matching_checkpoint(&old[..16], 16, false, &old[..16]), 0);
        assert_eq!(matching_checkpoint(&old, 16, true, &[]), 0);

        new[16] = 42;
        assert_eq!(matching_checkpoint(&old, 16, true, &new), 0);
        assert_eq!(matching_checkpoint(&old[..16], 16, false, &new), 16);
        new[15] = 99;
        assert_eq!(matching_checkpoint(&old[..16], 16, false, &new), 0);
    }
}
