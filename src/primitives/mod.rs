//! Reusable, architecture-agnostic neural primitives shared across decoders.
//!
//! Each submodule implements a focused building block (norms/clips/softcaps,
//! static and dynamic causal short convolutions, block attention residuals and
//! cross-pass message gates, relative-bias sink GQA, biased sparse MoE routing,
//! and generic looped-core execution schedules) with standalone unit tests.

pub(crate) mod attention;
pub(crate) mod attn_res;
pub(crate) mod conv;
pub(crate) mod loop_schedule;
pub(crate) mod moe;
pub(crate) mod norm;
