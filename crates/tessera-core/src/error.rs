use std::fmt;

#[derive(Debug)]
pub enum TesseraError {
  InvalidInput(String),
  ShapeMismatch(String),
  Safetensors(String),
  Io(String),
  Json(String),
  ParityViolation(String),
  InvariantViolation(String),
  Backend(String),
}

impl fmt::Display for TesseraError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
      Self::ShapeMismatch(msg) => write!(f, "shape mismatch: {msg}"),
      Self::Safetensors(msg) => write!(f, "safetensors error: {msg}"),
      Self::Io(msg) => write!(f, "io error: {msg}"),
      Self::Json(msg) => write!(f, "json error: {msg}"),
      Self::ParityViolation(msg) => write!(f, "parity violation: {msg}"),
      Self::InvariantViolation(msg) => write!(f, "invariant violation: {msg}"),
      Self::Backend(msg) => write!(f, "backend error: {msg}"),
    }
  }
}

impl std::error::Error for TesseraError {}

impl From<std::io::Error> for TesseraError {
  fn from(err: std::io::Error) -> Self {
    Self::Io(err.to_string())
  }
}

impl From<serde_json::Error> for TesseraError {
  fn from(err: serde_json::Error) -> Self {
    Self::Json(err.to_string())
  }
}

impl From<safetensors::SafeTensorError> for TesseraError {
  fn from(err: safetensors::SafeTensorError) -> Self {
    Self::Safetensors(err.to_string())
  }
}

impl From<std::num::TryFromIntError> for TesseraError {
  fn from(err: std::num::TryFromIntError) -> Self {
    Self::InvalidInput(format!("integer conversion overflow: {err}"))
  }
}

pub type TesseraResult<T> = Result<T, TesseraError>;
