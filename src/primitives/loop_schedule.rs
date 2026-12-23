//! Generic looped-core transformer execution schedule (`num_passes == 1` is non-looped).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LoopPhase { PreLoop, LoopFirstPass, LoopRepeatPass, PostLoop }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ExecStep {
    pub physical_layer: usize,
    pub cache_layer: usize,
    pub pass_idx: usize,
    pub loop_rel_idx: Option<usize>,
    pub is_block_boundary: bool,
    pub starts_repeat_pass: bool,
    pub captures_pre_loop: bool,
    pub phase: LoopPhase,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LoopSchedule {
    pub num_layers: usize,
    pub block_size: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
}

impl LoopSchedule {
    pub(crate) fn new(num_layers: usize, block_size: usize, core_start: usize, core_end: usize, num_passes: usize) -> Result<Self, String> {
        if num_layers == 0 || block_size == 0 || num_passes == 0 {
            return Err(format!("invalid loop schedule: L={num_layers}, B={block_size}, P={num_passes}"));
        }
        if num_passes > 1 {
            if core_start == 0 || core_end <= core_start || core_end > num_layers {
                return Err(format!("invalid loop core [{core_start}..{core_end}) for L={num_layers}"));
            }
            if !core_start.is_multiple_of(block_size) || !core_end.is_multiple_of(block_size) {
                return Err(format!("loop core [{core_start}..{core_end}) must align with block_size={block_size}"));
            }
        }
        Ok(Self { num_layers, block_size, core_start, core_end, num_passes })
    }

    #[inline] #[must_use]
    pub(crate) const fn core_len(&self) -> usize { if self.num_passes <= 1 { 0 } else { self.core_end - self.core_start } }

    #[inline] #[must_use]
    pub(crate) const fn total_cache_layers(&self) -> usize { self.num_layers + self.num_passes.saturating_sub(1) * self.core_len() }

    #[must_use]
    pub(crate) fn plan(&self) -> Vec<ExecStep> {
        let mut steps = Vec::with_capacity(self.total_cache_layers());
        let mk = |physical_layer: usize, cache_layer: usize, pass_idx: usize, loop_rel_idx: Option<usize>, phase: LoopPhase| ExecStep {
            physical_layer, cache_layer, pass_idx, loop_rel_idx,
            is_block_boundary: physical_layer.is_multiple_of(self.block_size),
            starts_repeat_pass: pass_idx > 0 && loop_rel_idx == Some(0),
            captures_pre_loop: phase == LoopPhase::LoopFirstPass && loop_rel_idx == Some(0),
            phase,
        };
        if self.num_passes <= 1 {
            return (0..self.num_layers).map(|l| mk(l, l, 0, None, LoopPhase::PreLoop)).collect();
        }
        for l in 0..self.core_start { steps.push(mk(l, l, 0, None, LoopPhase::PreLoop)); }
        let core_len = self.core_end - self.core_start;
        for pass in 0..self.num_passes {
            let phase = if pass == 0 { LoopPhase::LoopFirstPass } else { LoopPhase::LoopRepeatPass };
            for rel in 0..core_len {
                let l = self.core_start + rel;
                let cache = if pass == 0 { l } else { self.num_layers + (pass - 1) * core_len + rel };
                steps.push(mk(l, cache, pass, Some(rel), phase));
            }
        }
        for l in self.core_end..self.num_layers { steps.push(mk(l, l, 0, None, LoopPhase::PostLoop)); }
        steps
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loop_schedule_expands_looped_and_single_pass_models() {
        let plan = LoopSchedule::new(24, 6, 6, 18, 3).unwrap().plan();
        assert_eq!(plan.len(), 48);
        let mut seen = [false; 48];
        for s in &plan { assert!(!std::mem::replace(&mut seen[s.cache_layer], true)); }
        assert!(plan[6].captures_pre_loop && plan[18].starts_repeat_pass && plan[18].cache_layer == 24);
        assert!(plan[30].starts_repeat_pass && plan[30].cache_layer == 36 && plan[42].phase == LoopPhase::PostLoop);

        let single = LoopSchedule::new(24, 6, 0, 0, 1).unwrap().plan();
        assert_eq!(single.len(), 24);
        assert!(single.iter().all(|s| s.phase == LoopPhase::PreLoop && !s.starts_repeat_pass));
    }
}
