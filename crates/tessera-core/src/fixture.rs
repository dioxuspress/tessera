use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{TesseraError, TesseraResult};
use crate::sha256::sha256_hex;

/// SHA-256 lock of the NVIDIA L4 IEEE-754 FP32 golden fixture exported by
/// `reference/python/export_tessera_rust_fixture.py`.
pub const TESSERA_V1_FIXTURE_SHA256: &str =
  "1f77b7a3a8d6b727cf78db791e9a5a02d1b9d2ade5b646f81b7214a61b578bd6";

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TesseraBridgeConfig {
  pub vocab_size: usize,
  pub mask_token_id: usize,
  pub d_model: usize,
  pub num_heads: usize,
  pub head_dim: usize,
  pub conv_k: usize,
  pub right_conv_k: usize,
  pub num_experts: usize,
  pub top_k: usize,
  pub coreset_top_p: f32,
  pub d_ff: usize,
  pub lora_r: usize,
  pub lora_alpha: f32,
  pub prefix_len: usize,
  pub block_size: usize,
  pub decode_tau: f32,
  pub num_jev_grades: usize,
  pub norm_eps: f64,
  pub calibrated_temperature_t_star: f32,
  pub guardrail_min_jev_score: f32,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SerializedWeight {
  pub shape: Vec<usize>,
  pub data: Vec<f32>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TestInputs {
  pub batch_size: usize,
  pub prefix_ids: Vec<usize>,
  pub clean_active_ids: Vec<usize>,
  pub hazard_active_ids: Vec<usize>,
  pub corrupted_active_ids: Vec<usize>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct GoldenOutputs {
  pub s_prefix_state: Vec<f32>,
  pub left_conv_cache: Vec<f32>,
  pub clean_active_logits: Vec<f32>,
  pub nolora_active_logits: Vec<f32>,
  pub coreset_selected_experts: Vec<usize>,
  pub coreset_routing_weights: Vec<f32>,
  pub coreset_sizes: Vec<usize>,
  pub step0_masked_logits: Vec<f32>,
  pub parallel_unmasked_tokens: Vec<usize>,
  pub parallel_steps_per_sample: Vec<usize>,
  pub jev_clean_logits: Vec<f32>,
  pub jev_clean_probs: Vec<f32>,
  pub jev_clean_scores: Vec<f32>,
  pub jev_hazard_scores: Vec<f32>,
  pub jev_corrupted_scores: Vec<f32>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TesseraFixture {
  pub config: TesseraBridgeConfig,
  pub weights: BTreeMap<String, SerializedWeight>,
  pub test_inputs: TestInputs,
  pub pytorch_golden_outputs: GoldenOutputs,
}

#[derive(Debug, Clone)]
pub struct LoadedFixture {
  pub fixture: TesseraFixture,
  pub sha256: String,
  pub file_bytes: usize,
  pub path: PathBuf,
}

pub fn load_fixture_from_bytes(
  raw: &[u8],
  expected_sha256: Option<&str>,
) -> TesseraResult<(TesseraFixture, String)> {
  let actual = sha256_hex(raw);
  if let Some(expected) = expected_sha256
    && actual != expected
  {
    return Err(TesseraError::InvariantViolation(format!(
      "golden fixture SHA-256 mismatch: expected {expected}, got {actual}"
    )));
  }
  let fixture: TesseraFixture = serde_json::from_slice(raw)?;
  validate_config(&fixture.config)?;
  Ok((fixture, actual))
}

pub fn load_fixture_from_path(
  path: &Path,
  expected_sha256: Option<&str>,
) -> TesseraResult<LoadedFixture> {
  let raw = fs::read(path)?;
  let file_bytes = raw.len();
  let (fixture, sha256) = load_fixture_from_bytes(&raw, expected_sha256)?;
  Ok(LoadedFixture { fixture, sha256, file_bytes, path: path.to_path_buf() })
}

pub fn resolve_default_fixture_path() -> TesseraResult<PathBuf> {
  let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
  let workspace_fixture = manifest_dir
    .parent()
    .and_then(Path::parent)
    .map(|root| root.join("fixtures").join("tessera_rust_fixture.json"));

  let mut candidates = Vec::with_capacity(4);
  if let Some(path) = workspace_fixture {
    candidates.push(path);
  }
  candidates.push(PathBuf::from("fixtures/tessera_rust_fixture.json"));
  candidates.push(PathBuf::from("tessera_rust_fixture.json"));
  candidates.push(PathBuf::from("out/tessera_rust_fixture.json"));

  for path in candidates {
    if path.is_file() {
      return Ok(path);
    }
  }
  Err(TesseraError::Io(
    "tessera_rust_fixture.json not found in fixtures/, current directory, or out/".to_string(),
  ))
}

pub fn load_default_locked_fixture() -> TesseraResult<LoadedFixture> {
  let path = resolve_default_fixture_path()?;
  load_fixture_from_path(&path, Some(TESSERA_V1_FIXTURE_SHA256))
}

pub fn validate_config(cfg: &TesseraBridgeConfig) -> TesseraResult<()> {
  if cfg.d_model == 0 || cfg.num_heads == 0 || cfg.d_model != cfg.num_heads * cfg.head_dim {
    return Err(TesseraError::InvalidInput(format!(
      "d_model ({}) must equal num_heads ({}) * head_dim ({})",
      cfg.d_model, cfg.num_heads, cfg.head_dim
    )));
  }
  if cfg.conv_k < 2 || cfg.right_conv_k < 1 {
    return Err(TesseraError::InvalidInput(format!(
      "conv_k ({}) must be >= 2 and right_conv_k ({}) >= 1",
      cfg.conv_k, cfg.right_conv_k
    )));
  }
  if cfg.top_k == 0 || cfg.top_k > cfg.num_experts {
    return Err(TesseraError::InvalidInput(format!(
      "top_k ({}) must be within 1..={}",
      cfg.top_k, cfg.num_experts
    )));
  }
  if cfg.block_size == 0 || cfg.prefix_len == 0 || !cfg.prefix_len.is_multiple_of(cfg.block_size) {
    return Err(TesseraError::InvalidInput(format!(
      "prefix_len ({}) must be a positive multiple of block_size ({})",
      cfg.prefix_len, cfg.block_size
    )));
  }
  if cfg.calibrated_temperature_t_star <= 0.0 || !cfg.calibrated_temperature_t_star.is_finite() {
    return Err(TesseraError::InvalidInput(
      "calibrated_temperature_t_star must be finite and > 0".to_string(),
    ));
  }
  Ok(())
}
