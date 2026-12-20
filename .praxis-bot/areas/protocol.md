# Area Context Pack: Protocol Adapters & Pingora Boundary

## Scope & Crate Boundaries

- `crates/protocol` bridges network runtimes (Pingora by default, experimental Hyper behind `--no-default-features --features hyper`) to the `crates/filter` pipeline engine and `crates/core` runtime contracts.
- **Pingora owns** (do not reimplement in Praxis): HTTP/1.1 request-smuggling framing checks, HTTP/2 flow-control backpressure, upstream connection pooling, and HTTP/1.1 upgrade detection with bidirectional byte forwarding (WebSocket, etc.).
- **Praxis owns** (in `crates/protocol` and `crates/core`): hop-by-hop header stripping with conditional upgrade preservation, `Host` validation, `X-Forwarded-*` handling, reserved-header ingress rejection and egress stripping, retry/hedging orchestration, active health probes, admin endpoints, and filter pipeline dispatch.
- Listener protocol enums (`ProtocolKind`) and YAML validation live in `crates/core/src/config/listener.rs`; server bootstrap and `ArcSwap` pipeline reload wiring live in `crates/server`.

## Canonical Reference Files

- `crates/protocol/src/lib.rs` — Crate architecture, `Protocol` trait export, and mutually exclusive `pingora` / `hyper` `backend` selection.
- `crates/protocol/src/http/pingora/handler/mod.rs` — Pingora `ProxyHttp` lifecycle adapter invoking request, body, upstream, response, and trailer filter phases.
- `crates/protocol/src/http/pingora/handler/hop_by_hop.rs` — RFC 9110 hop-by-hop and `Connection`-nominated header stripping with WebSocket upgrade preservation.
- `crates/protocol/src/tcp/mod.rs` — L4 TCP proxy adapter, `TcpFilter` invocation, and connection lifecycle metrics.

## Common Review Traps

- **Mutually exclusive backends (`pingora` vs. `hyper`)**: Enabling both features triggers a `compile_error!`. Keep shared helpers backend-neutral and verify both `cargo check --workspace` and `make check-hyper` when touching `crates/protocol` or `crates/core`.
- **`Connection`-token smuggling & upgrade headers**: Clients must never erase protected headers (`Host`, `Content-Length`, `Forwarded`, `X-Forwarded-*`, `x-praxis-*`) by naming them in a `Connection` header; preserve `Upgrade` / `Connection: upgrade` only on validated HTTP/1.1 upgrades.
- **Pinning pipelines across async request lifetimes**: Call `pipeline.load()` on `Arc<ArcSwap<FilterPipeline>>` once at request start and hold that snapshot for the entire exchange so mid-flight config reloads cannot mix pipeline generations within one request.
- **Reload and graceful-shutdown boundaries**: Listener bind addresses, `ProtocolKind`, and TLS on/off state cannot hot-reload dynamically (a protocol change on a bound listener must reject the reload cleanly); certificate watcher tasks must register shutdown handles in `CertWatcherShutdowns`.

## Definition of Done

- Unit and protocol adapter tests pass in `crates/protocol` and `crates/core` (`cargo test -p praxis-proxy-protocol -p praxis-proxy-core`).
- If touching backend-shared code, verify Hyper compilation and unit tests (`make check-hyper` and `make test-hyper`).
- Add or update protocol YAML examples in `examples/configs/protocols/` and end-to-end integration/RFC checks in `tests/integration` and `tests/conformance`.
- Verify zero lint or doc warnings via `make fmt` and `make lint`.
