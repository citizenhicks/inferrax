//! Generic, architecture- and accelerator-agnostic PEFT LoRA adapter loader.
//!
//! Validates `adapter_config.json` and SafeTensors shapes at the boundary so
//! plug-in models in [`crate::models`] can attach both standard 2D linear LoRAs
//! and 3D stacked MoE expert LoRAs (per-expert or shared-A/shared-B factorized)
//! onto [`crate::backend::ComputeBackend`] with zero model-specific key tables.

use half::{bf16, f16};
use memmap2::{Mmap, MmapOptions};
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;
use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::ops::Range;
use std::path::{Component, Path, PathBuf};

#[derive(Clone, Debug)]
struct TensorLoc {
    shard: usize,
    range: Range<usize>,
    dtype: Dtype,
    shape: Vec<usize>,
}

/// Validated descriptor for a standard 2D LoRA pair (`A: [r, in_dim]`, `B: [out_dim, r]`).
#[derive(Clone, Debug)]
pub(crate) struct DenseLora {
    pub rank: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    pub scale: f32,
    a: TensorLoc,
    b: TensorLoc,
}

/// Validated descriptor for a 3D stacked MoE expert LoRA pair:
/// `A: [E_a, r, in_dim]`, `B: [E_b, out_dim, r]` where `E_a, E_b ∈ {1, num_experts}`.
#[derive(Clone, Debug)]
pub(crate) struct MoeLora {
    pub rank: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    pub experts_a: usize,
    pub experts_b: usize,
    pub scale: f32,
    a: TensorLoc,
    b: TensorLoc,
}

/// Immutable, validated PEFT LoRA adapter backed by read-only mmap'd SafeTensors shards.
pub struct LoraAdapter {
    dir: PathBuf,
    default_rank: usize,
    shards: Vec<Mmap>,
    dense: HashMap<String, DenseLora>,
    moe: HashMap<String, MoeLora>,
}

impl LoraAdapter {
    /// Open and validate a PEFT LoRA directory (`adapter_config.json` + `adapter_model.safetensors`).
    ///
    /// # Safety
    /// The SafeTensors files inside `dir` must not be modified or truncated while this
    /// adapter is alive (standard `memmap2` file-backing invariant).
    pub unsafe fn open(dir: &Path) -> Result<Self, String> {
        let cfg_path = dir.join("adapter_config.json");
        let cfg_file = File::open(&cfg_path)
            .map_err(|e| format!("failed to open {}: {e}", cfg_path.display()))?;
        let cfg: Value = serde_json::from_reader(std::io::BufReader::new(cfg_file))
            .map_err(|e| format!("invalid {}: {e}", cfg_path.display()))?;

        let peft_type = cfg.get("peft_type").and_then(Value::as_str).unwrap_or("LORA");
        if !peft_type.eq_ignore_ascii_case("LORA") {
            return Err(format!("unsupported peft_type {peft_type:?}; only LORA is supported"));
        }
        for flag in ["use_dora", "lora_bias", "fan_in_fan_out"] {
            if cfg.get(flag).and_then(Value::as_bool).unwrap_or(false) {
                return Err(format!("unsupported lora option {flag}=true"));
            }
        }
        let default_rank = cfg.get("r").and_then(Value::as_u64).filter(|&v| v > 0)
            .ok_or("adapter_config.json: missing or invalid rank `r`")? as usize;
        let default_alpha = cfg.get("lora_alpha").and_then(Value::as_f64)
            .ok_or("adapter_config.json: missing or invalid `lora_alpha`")? as f32;
        if !default_alpha.is_finite() {
            return Err("adapter_config.json: non-finite lora_alpha".into());
        }
        let use_rslora = cfg.get("use_rslora").and_then(Value::as_bool).unwrap_or(false);
        let alpha_pattern = parse_pattern_map(cfg.get("alpha_pattern"))?;
        let rank_pattern = parse_pattern_map(cfg.get("rank_pattern"))?;

        let shard_names = resolve_adapter_shards(dir)?;
        let mut shards = Vec::with_capacity(shard_names.len());
        let mut pairs: HashMap<String, (Option<TensorLoc>, Option<TensorLoc>)> = HashMap::new();

        for (shard_idx, name) in shard_names.iter().enumerate() {
            let file = File::open(dir.join(name))
                .map_err(|e| format!("failed to open lora shard {name}: {e}"))?;
            // SAFETY: caller guarantees files in `dir` stay immutable for the adapter's lifetime.
            let mmap = unsafe { MmapOptions::new().map(&file) }
                .map_err(|e| format!("failed to mmap lora shard {name}: {e}"))?;
            let (header_len, _) = SafeTensors::read_metadata(&mmap)
                .map_err(|e| format!("invalid safetensors header in {name}: {e}"))?;
            let data_start = 8usize.checked_add(header_len)
                .ok_or("safetensors header overflow")?;
            let st = SafeTensors::deserialize(&mmap)
                .map_err(|e| format!("failed to parse {name}: {e}"))?;
            for (tname, view) in st.tensors() {
                let dtype = view.dtype();
                if !matches!(dtype, Dtype::F32 | Dtype::BF16 | Dtype::F16) {
                    return Err(format!("unsupported lora tensor dtype {dtype:?} for {tname}"));
                }
                let Some((canonical, is_b)) = split_lora_tensor_name(&tname) else { continue };
                let base_ptr = mmap.as_ptr() as usize;
                let data_ptr = view.data().as_ptr() as usize;
                let start = data_ptr.checked_sub(base_ptr)
                    .filter(|&o| o >= data_start && o + view.data().len() <= mmap.len())
                    .ok_or_else(|| format!("invalid tensor offset in {name}: {tname}"))?;
                let loc = TensorLoc {
                    shard: shard_idx,
                    range: start..start + view.data().len(),
                    dtype,
                    shape: view.shape().to_vec(),
                };
                let slot = pairs.entry(canonical).or_insert((None, None));
                if is_b {
                    if slot.1.replace(loc).is_some() {
                        return Err(format!("duplicate lora_B tensor for {tname}"));
                    }
                } else if slot.0.replace(loc).is_some() {
                    return Err(format!("duplicate lora_A tensor for {tname}"));
                }
            }
            shards.push(mmap);
        }

        let mut dense = HashMap::new();
        let mut moe = HashMap::new();
        for (module, (opt_a, opt_b)) in pairs {
            let (a, b) = match (opt_a, opt_b) {
                (Some(a), Some(b)) => (a, b),
                _ => return Err(format!("incomplete lora_A/lora_B pair for module {module}")),
            };
            let pat_rank = lookup_pattern(&rank_pattern, &module).map(|v| v as usize);
            let alpha = lookup_pattern(&alpha_pattern, &module).unwrap_or(default_alpha);
            if !alpha.is_finite() {
                return Err(format!("invalid lora alpha for module {module}"));
            }
            let calc_scale = |ra: usize| -> Result<f32, String> {
                if let Some(pr) = pat_rank {
                    if pr != ra {
                        return Err(format!("lora rank_pattern mismatch for {module}: config {pr} != tensor {ra}"));
                    }
                }
                Ok(if use_rslora { alpha / (ra as f32).sqrt() } else { alpha / (ra as f32) })
            };

            match (a.shape.as_slice(), b.shape.as_slice()) {
                (&[ra, in_dim], &[out_dim, rb]) => {
                    if ra != rb || ra == 0 || in_dim == 0 || out_dim == 0 {
                        return Err(format!("lora shape mismatch for {module}: A={:?} B={:?}", a.shape, b.shape));
                    }
                    let scale = calc_scale(ra)?;
                    dense.insert(module, DenseLora { rank: ra, in_dim, out_dim, scale, a, b });
                }
                (&[ea, ra, in_dim], &[eb, out_dim, rb]) => {
                    if ra != rb || ra == 0 || ea == 0 || eb == 0 || in_dim == 0 || out_dim == 0 {
                        return Err(format!("moe lora shape mismatch for {module}: A={:?} B={:?}", a.shape, b.shape));
                    }
                    let scale = calc_scale(ra)?;
                    moe.insert(module, MoeLora { rank: ra, in_dim, out_dim, experts_a: ea, experts_b: eb, scale, a, b });
                }
                _ => {
                    return Err(format!("unsupported lora tensor rank for {module}: A={:?} B={:?}", a.shape, b.shape));
                }
            }
        }
        if dense.is_empty() && moe.is_empty() {
            return Err(format!("no lora_A/lora_B tensors found in {}", dir.display()));
        }
        Ok(Self { dir: dir.to_path_buf(), default_rank, shards, dense, moe })
    }

    pub fn dir(&self) -> &Path { &self.dir }
    pub fn default_rank(&self) -> usize { self.default_rank }
    pub fn dense_count(&self) -> usize { self.dense.len() }
    pub fn moe_count(&self) -> usize { self.moe.len() }

    /// Look up and validate a 2D dense LoRA matching a base weight key (e.g. `model.llm.layers.0.attn.wq_du.weight`).
    pub(crate) fn dense_for(&self, weight_key: &str, out_dim: usize, in_dim: usize) -> Result<Option<&DenseLora>, String> {
        let canon = canonical_module_key(weight_key);
        let Some(entry) = self.dense.get(canon) else { return Ok(None); };
        if entry.out_dim != out_dim || entry.in_dim != in_dim {
            return Err(format!(
                "lora dimension mismatch for {canon}: adapter ({}x{}) != base ({out_dim}x{in_dim})",
                entry.out_dim, entry.in_dim
            ));
        }
        Ok(Some(entry))
    }

    /// Look up and validate a 3D MoE expert LoRA matching a canonical expert module key
    /// (e.g. `model.llm.layers.0.mlp.experts.w1`).
    pub(crate) fn moe_for(&self, module_key: &str, num_experts: usize, out_dim: usize, in_dim: usize) -> Result<Option<&MoeLora>, String> {
        let canon = canonical_module_key(module_key);
        let Some(entry) = self.moe.get(canon) else { return Ok(None); };
        if entry.out_dim != out_dim || entry.in_dim != in_dim
            || (entry.experts_a != 1 && entry.experts_a != num_experts)
            || (entry.experts_b != 1 && entry.experts_b != num_experts)
        {
            return Err(format!(
                "moe lora mismatch for {canon}: adapter A=[{},{},{}] B=[{},{},{}] != base E={num_experts} ({out_dim}x{in_dim})",
                entry.experts_a, entry.rank, entry.in_dim, entry.experts_b, entry.out_dim, entry.rank
            ));
        }
        Ok(Some(entry))
    }

    /// Convert tensor `A` or `B` into tightly packed little-endian BF16 bytes (verified finite).
    pub(crate) fn dense_a_bf16(&self, d: &DenseLora) -> Result<Vec<u8>, String> { self.to_bf16_bytes(&d.a) }
    pub(crate) fn dense_b_bf16(&self, d: &DenseLora) -> Result<Vec<u8>, String> { self.to_bf16_bytes(&d.b) }
    pub(crate) fn moe_a_bf16(&self, m: &MoeLora) -> Result<Vec<u8>, String> { self.to_bf16_bytes(&m.a) }
    pub(crate) fn moe_b_bf16(&self, m: &MoeLora) -> Result<Vec<u8>, String> { self.to_bf16_bytes(&m.b) }

    /// CPU reference: `y[i] += scale * ((x @ A^T) @ B^T)[i]` (BF16-quantized weights matching GPU).
    pub(crate) fn apply_dense_cpu(&self, d: &DenseLora, x: &[f32], y: &mut [f32]) -> Result<(), String> {
        let a = self.to_f32_bf16_rounded(&d.a)?;
        let b = self.to_f32_bf16_rounded(&d.b)?;
        let mut h = vec![0.0f32; d.rank];
        for (r, hr) in h.iter_mut().enumerate() {
            *hr = crate::primitives::norm::dot_f32(x, &a[r * d.in_dim..(r + 1) * d.in_dim]);
        }
        for (o, yo) in y.iter_mut().enumerate() {
            *yo += d.scale * crate::primitives::norm::dot_f32(&h, &b[o * d.rank..(o + 1) * d.rank]);
        }
        Ok(())
    }

    /// CPU reference for 3D MoE expert LoRA on a single expert `eid`:
    /// `y[o] += scale * ((x @ A[ea]^T) @ B[eb]^T)[o]` (with `stride` = 2 for interleaved w13, 1 for w2).
    pub(crate) fn apply_moe_cpu(
        &self, m: &MoeLora, eid: usize, x: &[f32], y: &mut [f32], out_offset: usize, out_stride: usize,
    ) -> Result<(), String> {
        let a = self.to_f32_bf16_rounded(&m.a)?;
        let b = self.to_f32_bf16_rounded(&m.b)?;
        let ea = if m.experts_a == 1 { 0 } else { eid };
        let eb = if m.experts_b == 1 { 0 } else { eid };
        let a_base = ea * m.rank * m.in_dim;
        let b_base = eb * m.out_dim * m.rank;
        let mut h = vec![0.0f32; m.rank];
        for (r, hr) in h.iter_mut().enumerate() {
            *hr = crate::primitives::norm::dot_f32(x, &a[a_base + r * m.in_dim..a_base + (r + 1) * m.in_dim]);
        }
        for o in 0..m.out_dim {
            let dot = crate::primitives::norm::dot_f32(&h, &b[b_base + o * m.rank..b_base + (o + 1) * m.rank]);
            y[o * out_stride + out_offset] += m.scale * dot;
        }
        Ok(())
    }

    fn raw_slice(&self, loc: &TensorLoc) -> &[u8] {
        &self.shards[loc.shard][loc.range.clone()]
    }

    fn to_f32_vec(&self, loc: &TensorLoc) -> Result<Vec<f32>, String> {
        let bytes = self.raw_slice(loc);
        let vals: Vec<f32> = match loc.dtype {
            Dtype::F32 => bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
            Dtype::BF16 => bytes.chunks_exact(2).map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32()).collect(),
            Dtype::F16 => bytes.chunks_exact(2).map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32()).collect(),
            other => return Err(format!("unsupported lora dtype {other:?}")),
        };
        if !vals.iter().all(|v| v.is_finite()) {
            return Err("non-finite weight in lora adapter".into());
        }
        Ok(vals)
    }

    fn to_f32_bf16_rounded(&self, loc: &TensorLoc) -> Result<Vec<f32>, String> {
        Ok(self.to_f32_vec(loc)?.into_iter().map(|v| bf16::from_f32(v).to_f32()).collect())
    }

    fn to_bf16_bytes(&self, loc: &TensorLoc) -> Result<Vec<u8>, String> {
        let bytes = self.raw_slice(loc);
        if loc.dtype == Dtype::BF16 {
            for ch in bytes.chunks_exact(2) {
                if !bf16::from_le_bytes([ch[0], ch[1]]).to_f32().is_finite() {
                    return Err("non-finite bf16 weight in lora adapter".into());
                }
            }
            return Ok(bytes.to_vec());
        }
        let vals = self.to_f32_vec(loc)?;
        let mut out = Vec::with_capacity(vals.len() * 2);
        for v in vals {
            out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        Ok(out)
    }
}

/// Strip wrapper prefixes and trailing `.weight` so adapter keys and base checkpoint keys
/// canonicalize identically across PEFT, HuggingFace, MLX, and Tinker layouts.
pub(crate) fn canonical_module_key(key: &str) -> &str {
    let mut s = key.strip_suffix(".weight").unwrap_or(key);
    loop {
        let next = s
            .strip_prefix("base_model.model.")
            .or_else(|| s.strip_prefix("model.llm."))
            .or_else(|| s.strip_prefix("model.language_model."))
            .or_else(|| s.strip_prefix("language_model.model."))
            .or_else(|| s.strip_prefix("language_model."))
            .or_else(|| s.strip_prefix("llm."))
            .or_else(|| s.strip_prefix("model."));
        match next {
            Some(rest) => s = rest,
            None => return s,
        }
    }
}

fn split_lora_tensor_name(name: &str) -> Option<(String, bool)> {
    for (suf, is_b) in [
        (".lora_A.weight", false),
        (".lora_B.weight", true),
        (".lora_A.default.weight", false),
        (".lora_B.default.weight", true),
        (".lora_A", false),
        (".lora_B", true),
    ] {
        if let Some(stem) = name.strip_suffix(suf) {
            return Some((canonical_module_key(stem).to_owned(), is_b));
        }
    }
    None
}

fn parse_pattern_map(val: Option<&Value>) -> Result<HashMap<String, f32>, String> {
    let mut out = HashMap::new();
    let Some(obj) = val.and_then(Value::as_object) else { return Ok(out); };
    for (k, v) in obj {
        let num = v.as_f64().filter(|x| x.is_finite() && *x > 0.0)
            .ok_or_else(|| format!("invalid lora pattern value for {k}"))? as f32;
        out.insert(k.clone(), num);
    }
    Ok(out)
}

fn lookup_pattern(map: &HashMap<String, f32>, module: &str) -> Option<f32> {
    if let Some(&v) = map.get(module) { return Some(v); }
    map.iter().find(|(k, _)| module.ends_with(k.as_str())).map(|(_, &v)| v)
}

fn resolve_adapter_shards(dir: &Path) -> Result<Vec<String>, String> {
    let index = dir.join("adapter_model.safetensors.index.json");
    if index.try_exists().map_err(|e| e.to_string())? {
        let f = File::open(&index).map_err(|e| format!("{}: {e}", index.display()))?;
        let v: Value = serde_json::from_reader(std::io::BufReader::new(f))
            .map_err(|e| format!("{}: {e}", index.display()))?;
        let map = v.get("weight_map").and_then(Value::as_object)
            .ok_or("adapter_model.safetensors.index.json: missing weight_map")?;
        let mut names = BTreeSet::new();
        for fname in map.values() {
            let s = fname.as_str().ok_or("invalid shard filename in adapter index")?;
            let p = Path::new(s);
            if p.is_absolute() || p.components().any(|c| matches!(c, Component::ParentDir)) {
                return Err(format!("adapter shard path escapes directory: {s}"));
            }
            names.insert(s.to_owned());
        }
        return Ok(names.into_iter().collect());
    }
    let single = dir.join("adapter_model.safetensors");
    if single.try_exists().map_err(|e| e.to_string())? {
        return Ok(vec!["adapter_model.safetensors".to_owned()]);
    }
    Err(format!("missing adapter_model.safetensors in {}", dir.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_module_key_matches_peft_tinker_and_hf_prefixes() {
        assert_eq!(canonical_module_key("model.llm.layers.0.attn.wq_du.weight"), "layers.0.attn.wq_du");
        assert_eq!(canonical_module_key("language_model.layers.0.attn.wq_du"), "layers.0.attn.wq_du");
        assert_eq!(canonical_module_key("base_model.model.model.language_model.layers.3.self_attn.q_proj.weight"), "layers.3.self_attn.q_proj");
        assert_eq!(split_lora_tensor_name("language_model.layers.0.mlp.experts.w1.lora_A.weight"), Some(("layers.0.mlp.experts.w1".into(), false)));
        assert_eq!(split_lora_tensor_name("base_model.model.layers.2.self_attn.o_proj.lora_B.default.weight"), Some(("layers.2.self_attn.o_proj".into(), true)));
    }
}
