//! Static and dynamic depthwise causal 1D short convolutions with snapshot/restore.

#[derive(Clone, Debug)]
pub(crate) struct CausalConv1dState {
    channels: usize,
    kernel_size: usize,
    history: Vec<f32>,
}

impl CausalConv1dState {
    pub(crate) fn new(channels: usize, kernel_size: usize) -> Result<Self, String> {
        if channels == 0 || kernel_size == 0 {
            return Err(format!("invalid causal conv1d dims: channels={channels}, kernel_size={kernel_size}"));
        }
        Ok(Self { channels, kernel_size, history: vec![0.0; channels * (kernel_size - 1)] })
    }

    #[must_use]
    pub(crate) fn snapshot(&self) -> Vec<f32> { self.history.clone() }

    pub(crate) fn restore(&mut self, snap: &[f32]) -> bool {
        if snap.len() != self.history.len() { return false; }
        self.history.copy_from_slice(snap);
        true
    }

    pub(crate) fn step_static_residual(&mut self, x: &mut [f32], weight: &[f32]) -> Result<(), String> {
        let (c, k, hl) = (self.channels, self.kernel_size, self.kernel_size - 1);
        if x.len() != c || weight.len() != c * k {
            return Err(format!("static conv1d mismatch: x={}, w={}, c={c}, k={k}", x.len(), weight.len()));
        }
        let inv = ((k + 1) as f32).sqrt().recip();
        for ch in 0..c {
            let (cur, w, h) = (x[ch], &weight[ch * k..(ch + 1) * k], &mut self.history[ch * hl..(ch + 1) * hl]);
            let acc = cur * w[k - 1] + h.iter().zip(w).map(|(&hv, &wv)| hv * wv).sum::<f32>();
            if hl > 0 { h.copy_within(1..hl, 0); h[hl - 1] = cur; }
            x[ch] = (acc + cur) * inv;
        }
        Ok(())
    }

    pub(crate) fn step_dynamic_residual(&mut self, x: &mut [f32], static_w: &[f32], dyn_w: &[f32], num_heads: usize) -> Result<(), String> {
        let (c, k, hl) = (self.channels, self.kernel_size, self.kernel_size - 1);
        if num_heads == 0 || !c.is_multiple_of(num_heads) || x.len() != c || static_w.len() != k * c || dyn_w.len() != num_heads * k {
            return Err("dynamic conv1d dimension mismatch".into());
        }
        let (hd, inv) = (c / num_heads, ((2 * k + 1) as f32).sqrt().recip());
        for head in 0..num_heads {
            let dw = &dyn_w[head * k..(head + 1) * k];
            for ch in head * hd..(head + 1) * hd {
                let (cur, h) = (x[ch], &mut self.history[ch * hl..(ch + 1) * hl]);
                let mut acc = cur * (static_w[ch] + dw[0]);
                for lag in 1..k { acc += h[hl - lag] * (static_w[lag * c + ch] + dw[lag]); }
                if hl > 0 { h.copy_within(1..hl, 0); h[hl - 1] = cur; }
                x[ch] = (acc + cur) * inv;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_and_dynamic_causal_conv_match_reference_and_rewind() {
        let w = [0.1f32, 0.2, 0.3, 0.4, -0.5, 0.0, 0.5, 1.0];
        let inputs = [[1.0f32, 2.0], [3.0, -1.0], [0.5, 4.0], [-2.0, 0.25]];
        let scale = 5.0f32.sqrt().recip();
        let (mut st, mut snap) = (CausalConv1dState::new(2, 4).unwrap(), Vec::new());
        for (t, &inp) in inputs.iter().enumerate() {
            if t == 2 { snap = st.snapshot(); }
            let mut x = inp;
            st.step_static_residual(&mut x, &w).unwrap();
            for ch in 0..2 {
                let conv: f32 = (0..4).filter_map(|j| {
                    let s = t as isize - (3 - j) as isize;
                    (s >= 0).then(|| inputs[s as usize][ch] * w[ch * 4 + j])
                }).sum();
                assert!((x[ch] - (conv + inp[ch]) * scale).abs() < 1e-6);
            }
        }
        assert!(st.restore(&snap));
        let mut x2 = inputs[2];
        st.step_static_residual(&mut x2, &w).unwrap();
        assert!((x2[0] - (0.2 * 1.0 + 0.3 * 3.0 + 0.4 * 0.5 + 0.5) * scale).abs() < 1e-6);

        let sw = [0.5f32, 1.0, 0.25, -0.5, 0.1, 0.2];
        let mut dst = CausalConv1dState::new(2, 3).unwrap();
        let (mut x0, mut x1, dsc) = ([2.0f32, -1.0], [3.0f32, 4.0], 7.0f32.sqrt().recip());
        dst.step_dynamic_residual(&mut x0, &sw, &[0.1, 0.2, 0.3], 1).unwrap();
        assert!((x0[0] - (2.0 * 0.6 + 2.0) * dsc).abs() < 1e-6);
        dst.step_dynamic_residual(&mut x1, &sw, &[-0.2, 0.4, -0.1], 1).unwrap();
        assert!((x1[0] - (3.0 * 0.3 + 2.0 * 0.65 + 3.0) * dsc).abs() < 1e-6);
        assert!((x1[1] - (4.0 * 0.8 - (-0.1) + 4.0) * dsc).abs() < 1e-6);
    }
}
