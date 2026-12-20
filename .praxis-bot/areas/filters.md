# Area Context Pack: Filters & Pipeline Engine

## Scope & Crate Boundaries

- `crates/filter` owns the `HttpFilter` (`crates/filter/src/filter.rs`), `TcpFilter` (`crates/filter/src/tcp_filter.rs`), and `UdpFilter` traits, pipeline execution, branch-chain evaluation, request/response conditions, body buffering modes, `FilterRegistry`, and all built-in filters.
- Built-in HTTP filters live under `crates/filter/src/builtins/http/` across five categories: `observability`, `payload_processing`, `security`, `traffic_management`, and `transformation`. Built-in TCP filters live under `crates/filter/src/builtins/tcp/`.
- Boundary with `crates/core`: top-level YAML config structs, listener/cluster validation, and shared header constants (`crates/core/src/reserved_headers.rs`) belong in `crates/core`, while filter-specific YAML config structs live inside the filter module and deserialize via `parse_filter_config`.
- Boundary with `crates/protocol`: filters mutate `HttpFilterContext` and return `FilterAction` values; wire I/O, socket management, and Pingora/Hyper session adapters stay in `crates/protocol`.

## Canonical Reference Files

- `crates/filter/src/filter.rs` — `HttpFilter` trait hooks (`on_request_head`, `on_request`, `on_request_body`, `on_response`, `on_response_body`), capability flags, and `BodyMode` contracts.
- `crates/filter/src/registry.rs` — `FilterRegistry` factory registration (`register_http_builtins`, `register_tcp_builtins`) and `SecurityClass` classification (`Standard` vs. `Security`).
- `crates/filter/src/builtins/http/observability/request_id.rs` — Canonical built-in HTTP filter illustrating `#[serde(deny_unknown_fields)]`, header validation, provenance state (`ClientSuppliedId`), `ctx.id_generator`, and unit tests.
- `crates/filter/src/builtins/http/transformation/header/mod.rs` — Request/response header manipulation respecting reserved-header boundaries.

## Common Review Traps

- **Reserved header spoofing & response leakage**: Headers matching `x-praxis-*`, `x-ext-protocol-*`, or `x-ext-agent-*` (`crates/core/src/reserved_headers.rs`) cannot be sent by clients (rejected with `400`) and are stripped at egress. Proxy-generated request headers (like generated correlation IDs) must not be echoed onto client responses unless recording client-supplied provenance (`tests/security`).
- **Header-before-body & streaming discipline**: `on_request` runs before body chunks unless `BodyMode::StreamBuffer` is declared. Streaming and SSE filters must use `BodyMode::Stream` and process chunks incrementally rather than buffering full bodies.
- **Branch-chain hook restrictions**: Filters inside branch sub-chains execute `on_request` and `on_response` only—`on_request_body` and `on_response_body` are never called inside branches.
- **Dedicated path/URL rewrites & hot-reload safety**: Do not set `ctx.rewritten_path` inside non-rewrite filters (use `path_rewrite` or `url_rewrite`). Declare external config paths in `referenced_files()` and honor `validation_only` so candidate hot-reloads open no network or file sinks.
- **FIPS-safe ID and hash helpers**: Never add `uuid` or hash crates/features that pull `sha2`, `ring`, or `aws-lc-rs` into `Cargo.toml`; reuse `ctx.id_generator` (`crates/core/src/id.rs`) or `openssl`.

## Definition of Done

- Implement `HttpFilter` or `TcpFilter` with `#[serde(deny_unknown_fields)]` config validation and register the factory in `crates/filter/src/registry.rs` (gated behind an off-by-default feature and added to `check-features` in `Makefile` when experimental).
- Add unit tests and doctests covering happy paths, malformed config rejection, and header/body edge cases (`cargo test -p praxis-proxy-filter`).
- Add a documented YAML example under `examples/configs/` and run `cargo xtask sync-example-readme --fix`.
- Add a real end-to-end functional test in `tests/integration/tests/suite/examples/` (`cargo test -p praxis-tests-integration --test suite`).
