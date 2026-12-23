//! The error that every NIF returns.

use std::collections::HashMap;

use rustler::NifMap;

/// Reaches Elixir as `{:error, %{type, message, details}}`.
/// `WhisperCpp.Error` maps `type` to a reason atom.
#[derive(Debug, NifMap)]
pub(crate) struct NativeError {
    pub(crate) r#type: String,
    pub(crate) message: String,
    pub(crate) details: HashMap<String, String>,
}

impl NativeError {
    pub(crate) fn new(type_name: &str, message: impl Into<String>) -> Self {
        Self {
            r#type: type_name.to_owned(),
            message: message.into(),
            details: HashMap::new(),
        }
    }

    pub(crate) fn with_detail(mut self, key: &str, value: impl Into<String>) -> Self {
        self.details.insert(key.to_owned(), value.into());
        self
    }
}

pub(crate) fn inference_error(message: impl Into<String>) -> NativeError {
    NativeError::new("inference_error", message)
}

pub(crate) fn invalid_request(message: impl Into<String>) -> NativeError {
    NativeError::new("invalid_request", message)
}

pub(crate) fn load_error(message: impl Into<String>) -> NativeError {
    NativeError::new("load_error", message)
}
