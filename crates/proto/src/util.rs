//! Helpers shared by every backend binary: replies, model paths and the serve loop.

use crate::backend::{ModelOptions, Reply, Result as RpcResult};
use crate::{Backend, BackendServer};
use std::path::{Path, PathBuf};
use tonic::Response;

/// The `Health` answer LocalAI expects.
pub fn health_ok() -> Response<Reply> {
    Response::new(Reply {
        message: b"OK".to_vec(),
        ..Default::default()
    })
}

pub fn ok(message: impl Into<String>) -> Response<RpcResult> {
    Response::new(RpcResult {
        success: true,
        message: message.into(),
        ..Default::default()
    })
}

pub fn fail(message: impl Into<String>) -> Response<RpcResult> {
    Response::new(RpcResult {
        success: false,
        message: message.into(),
        ..Default::default()
    })
}

/// `ModelFile` if set, else `ModelPath/Model` (LocalAI sends both forms).
pub fn model_file(o: &ModelOptions) -> PathBuf {
    if o.model_file.is_empty() {
        Path::new(&o.model_path).join(&o.model)
    } else {
        PathBuf::from(&o.model_file)
    }
}

/// Listen address from `--addr=host:port` / `--addr host:port`, the flag LocalAI passes to
/// every backend it starts.
pub fn addr_arg(default: &str) -> String {
    let args: Vec<String> = std::env::args().collect();
    for (i, a) in args.iter().enumerate() {
        if let Some(v) = a.strip_prefix("--addr=") {
            return v.to_string();
        }
        if (a == "--addr" || a == "-addr")
            && let Some(v) = args.get(i + 1)
        {
            return v.clone();
        }
    }
    default.to_string()
}

/// Serves `backend` on the address from `--addr` until the process is killed.
pub async fn serve<B: Backend>(
    name: &str,
    backend: B,
    default_addr: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let addr = addr_arg(default_addr).parse()?;
    eprintln!("{name} listening on {addr}");
    tonic::transport::Server::builder()
        .add_service(BackendServer::new(backend))
        .serve(addr)
        .await?;
    Ok(())
}
