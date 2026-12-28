//! LocalAI `backend.proto`, vendored from mudler/LocalAI@207c06f (MIT).

#[allow(clippy::all)]
pub mod backend {
    tonic::include_proto!("backend");
}

pub use backend::backend_client::BackendClient;
pub use backend::backend_server::{Backend, BackendServer};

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
