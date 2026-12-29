use std::future::Future;
use std::io;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::extract::DefaultBodyLimit;
use axum::routing::{get, post};
use tokio::net::{TcpListener, TcpStream};
use warp_security::{SecurityConfig, security_layer};

use crate::routes;
use crate::state::AppState;

pub struct NoDelayTcpListener(pub TcpListener);

impl axum::serve::Listener for NoDelayTcpListener {
    type Io = TcpStream;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        loop {
            match self.0.accept().await {
                Ok((stream, addr)) => {
                    let _ = stream.set_nodelay(true);
                    return (stream, addr);
                }
                Err(err) => {
                    tracing::warn!("TCP accept error: {err}");
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            }
        }
    }

    fn local_addr(&self) -> io::Result<Self::Addr> {
        self.0.local_addr()
    }
}

pub fn build_router(state: Arc<AppState>, security_cfg: Arc<SecurityConfig>) -> Router {
    Router::new()
        .route("/v1/chat/completions", post(routes::chat::chat_completions))
        .route("/v1/classify", post(routes::classify::classify))
        .route("/v1/embeddings", post(routes::embeddings::embeddings))
        .route("/v1/rerank", post(routes::rerank::rerank))
        .route(
            "/v1/requests/{id}/answer-now",
            post(routes::ops::answer_now),
        )
        .route("/v1/models", get(routes::ops::list_models))
        .route("/health", get(routes::ops::health))
        .route("/metrics", get(routes::ops::metrics))
        .fallback(routes::ops::not_found)
        .with_state(state)
        .layer(DefaultBodyLimit::disable())
        .layer(security_layer(security_cfg))
}

pub async fn serve_with_shutdown<F>(
    listener: TcpListener,
    state: Arc<AppState>,
    security_cfg: Arc<SecurityConfig>,
    shutdown: F,
) -> io::Result<()>
where
    F: Future<Output = ()> + Send + 'static,
{
    let router = build_router(Arc::clone(&state), security_cfg);
    let serve_result = axum::serve(NoDelayTcpListener(listener), router)
        .with_graceful_shutdown(shutdown)
        .await;
    state.shutdown().await;
    serve_result
}
