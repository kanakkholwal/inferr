//! LocalAI `backend.proto`, vendored from mudler/LocalAI@207c06f (MIT).

#[allow(clippy::all)]
pub mod backend {
    tonic::include_proto!("backend");
}

pub use backend::backend_client::BackendClient;
pub use backend::backend_server::{Backend, BackendServer};

pub mod util;
pub use util::addr_arg;
