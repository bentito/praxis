# Praxis Cross-Cutting Engineering Invariants

These non-negotiable rules apply to every contribution in this repository alongside `AGENTS.md` and `Cargo.toml`.

## 1. Strict Crate Layering

- Crate dependency flow is strictly one-way: `crates/server` -> `crates/protocol` -> `crates/filter` -> `crates/core` -> `crates/tls`.
- Lower crates never depend upward (for example, `crates/core` must never import from `crates/filter` or `crates/protocol`).
- Shared configuration schemas, validation rules, error types, and reserved header constants live in `crates/core`.

## 2. Rust Safety & Workspace Lint Hygiene

- `unsafe_code = "deny"` across the workspace in `Cargo.toml`; new crates add `#![forbid(unsafe_code)]` at the crate root.
- Production code paths forbid `.unwrap()`, `.expect()`, `panic!()`, `todo!()`, and `unimplemented!()`. Propagate typed or boxed errors explicitly.
- Numeric and slice safety: `as_conversions = "deny"` (use `From` / `TryFrom`), `arithmetic_side_effects = "deny"` (use `checked_*`, `saturating_*`, or `wrapping_*`), and `indexing_slicing = "deny"` (use `.get()` and `Option`/`Result` combinators).
- Keep functions under 30 lines (`too_many_lines`), place `#[serde(deny_unknown_fields)]` on config structs, use enums rather than strings for fixed value sets, and document every item (private items included).
- Use `foo.rs` module files rather than `foo/mod.rs` for new modules, and never silence lints with `#[allow]` in production code (use `#[expect(lint, reason = "...")]` only when justified).

## 3. FIPS 140-3 & Cryptography Supply-Chain Hygiene

- Never pull banned non-FIPS cryptography crates (`ring`, `aws-lc-rs`, `aws-lc-sys`, `sha2`, `hmac`, `boring`) into the proxy's FIPS dependency graph (`make fips-deps` in `Makefile` enforces this).
- Keep `rustls` and `tokio-rustls` on `default-features = false`. All TLS cryptography routes through the OpenSSL-backed provider installed in `crates/tls/src/provider.rs`, and general cryptography uses the system `openssl` crate without `vendored`.

## 4. Client-Unspoofable Reserved Headers

- Header prefixes `x-praxis-*`, `x-ext-protocol-*`, and `x-ext-agent-*` in `crates/core/src/reserved_headers.rs` are proxy-internal trust namespaces.
- Client requests arriving with any reserved prefix are rejected with HTTP `400`, stripped before forwarding to upstreams, and stripped from backend responses.

## 5. Diff Discipline & Verification

- Keep pull requests focused and within the reviewable PR size cap: at most 500 added lines of production code per PR (enforced by CI; tests, docs, examples, benchmarks, and `Cargo.toml` / `Cargo.lock` don't count). Split bigger changes into a stack, and add a `CHANGELOG.md` `[Unreleased]` entry for user-visible changes.
- New capabilities require unit tests, an example YAML config under `examples/configs/`, a functional end-to-end test in `tests/integration/tests/suite/examples/`, and updated README tables (`cargo xtask sync-example-readme --fix`).
- Sign off every commit with human DCO (`git commit -s`) and cryptographic GPG/SSH signing using a conventional commit subject (`type(scope): summary`, <= 72 chars). Never list an AI tool as author, co-author, or signatory.
