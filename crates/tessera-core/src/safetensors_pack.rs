use std::collections::{BTreeMap, HashMap};

use safetensors::tensor::{Dtype as SafeDtype, SafeTensors, TensorView};
use serde::Serialize;

use crate::error::{TesseraError, TesseraResult};
use crate::fixture::SerializedWeight;
use crate::sha256::sha256_hex;

#[derive(Debug, Clone, Serialize)]
pub struct SafetensorsHeaderReport {
  pub total_bytes: usize,
  pub header_json_bytes: usize,
  pub tensor_count: usize,
  pub total_f32_params: usize,
  pub sha256: String,
}

pub fn pack_weights_to_safetensors_bytes(
  weights: &BTreeMap<String, SerializedWeight>,
) -> TesseraResult<Vec<u8>> {
  let mut raw_buffers: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
  for (name, w) in weights {
    let expected_elems: usize = w.shape.iter().copied().product();
    if expected_elems != w.data.len() {
      return Err(TesseraError::ShapeMismatch(format!(
        "weight {name} shape {:?} expects {expected_elems} floats, got {}",
        w.shape,
        w.data.len()
      )));
    }
    let mut buf = Vec::with_capacity(w.data.len() * 4);
    for &val in &w.data {
      if !val.is_finite() {
        return Err(TesseraError::InvalidInput(format!("non-finite weight value in {name}")));
      }
      buf.extend_from_slice(&val.to_le_bytes());
    }
    raw_buffers.insert(name.clone(), (w.shape.clone(), buf));
  }

  let mut views = Vec::with_capacity(raw_buffers.len());
  for (name, (shape, bytes)) in &raw_buffers {
    let tv = TensorView::new(SafeDtype::F32, shape.clone(), bytes.as_slice())?;
    views.push((name.as_str(), tv));
  }

  // Single metadata key guarantees deterministic JSON header serialization across HashMap seeds.
  let mut meta = HashMap::with_capacity(1);
  meta.insert("project".to_string(), "tessera-v1.0.0-rust-safetensors".to_string());
  let serialized = safetensors::tensor::serialize(views, Some(meta))?;
  Ok(serialized)
}

pub fn inspect_safetensors_header(st_bytes: &[u8]) -> TesseraResult<SafetensorsHeaderReport> {
  let header_slice = st_bytes
    .get(0..8)
    .ok_or_else(|| TesseraError::Safetensors("buffer shorter than 8-byte header".to_string()))?;
  let mut len_arr = [0_u8; 8];
  len_arr.copy_from_slice(header_slice);
  let header_len = usize::try_from(u64::from_le_bytes(len_arr))?;
  let st = SafeTensors::deserialize(st_bytes)?;

  let mut total_f32_params = 0_usize;
  for name in st.names() {
    let view = st.tensor(name)?;
    if view.dtype() != SafeDtype::F32 {
      return Err(TesseraError::Safetensors(format!(
        "tensor {name} has unexpected dtype {:?}",
        view.dtype()
      )));
    }
    let elems: usize = view.shape().iter().copied().product();
    total_f32_params += elems;
  }

  Ok(SafetensorsHeaderReport {
    total_bytes: st_bytes.len(),
    header_json_bytes: header_len,
    tensor_count: st.names().len(),
    total_f32_params,
    sha256: sha256_hex(st_bytes),
  })
}

pub fn decode_f32_view(
  st: &SafeTensors<'_>,
  name: &str,
  expected_len: usize,
) -> TesseraResult<Vec<f32>> {
  let view = st.tensor(name)?;
  if view.dtype() != SafeDtype::F32 {
    return Err(TesseraError::Safetensors(format!(
      "tensor {name} is {:?}, expected F32",
      view.dtype()
    )));
  }
  let raw = view.data();
  let (chunks, rem) = raw.as_chunks::<4>();
  if !rem.is_empty() {
    return Err(TesseraError::Safetensors(format!(
      "tensor {name} byte slice is not 4-byte aligned"
    )));
  }
  if chunks.len() != expected_len {
    return Err(TesseraError::ShapeMismatch(format!(
      "tensor {name} length mismatch: expected {expected_len}, got {}",
      chunks.len()
    )));
  }
  let mut out = Vec::with_capacity(chunks.len());
  for &b4 in chunks {
    out.push(f32::from_le_bytes(b4));
  }
  Ok(out)
}
