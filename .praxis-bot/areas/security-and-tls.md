# Area Context Pack: Security, TLS & FIPS Compliance

## Scope & Crate Boundaries

- `crates/tls` sits at the bottom of the workspace graph (`crates/server` -> `crates/protocol` -> `crates/filter` -> `crates/core` -> `crates/tls`) and owns TLS listener/cluster configuration, SNI certificate resolution (including wildcards), mTLS client/server verification, SPIFFE SVID validation, cert hot-reload watchers, and the process-wide `rustls` OpenSSL crypto provider.
- `crates/core` owns proxy-wide security invariants such as client-unspoofable reserved header namespaces (`crates/core/src/reserved_headers.rs`) and `InsecureOptions` posture gating.
- HTTP security policy filters (`cors`, `csrf`, `ip_acl`, `rate_limit`, `guardrails`, `credential_injection`, `forwarded_headers`, `peer_identity_trust`, `policy`) live in `crates/filter` and register with `SecurityClass::Security`.

## Canonical Reference Files

- `crates/tls/src/provider.rs` — Process-wide installation of the OpenSSL-backed `rustls` `CryptoProvider` and `PRAXIS_REQUIRE_FIPS` kernel/policy/provider startup verification.
- `crates/tls/src/setup.rs` — Server and upstream TLS builder setup, SNI resolver wiring, and FIPS posture checks.
- `crates/tls/src/client_auth.rs` — Downstream mTLS client certificate verification and trust-anchor loading.
- `crates/core/src/reserved_headers.rs` — `RESERVED_HEADER_PREFIXES`, `HOP_BY_HOP_HEADERS`, and `is_connection_token_protected` anti-spoofing guards.

## Common Review Traps

- **Breaking the FIPS 140-3 dependency graph**: Never enable default features on `rustls`, `tokio-rustls`, `jsonwebtoken`, `x509-parser`, or `spiffe`, and never introduce `ring`, `aws-lc-rs`, `sha2`, `hmac`, or `boring` into the FIPS build graph (`make fips-deps` in `Makefile` fails CI immediately).
- **Late `CryptoProvider` initialization**: `praxis_tls::provider::install()` must run before building any listener or upstream connector; never install a fallback non-OpenSSL provider in production code, and fail closed when `PRAXIS_REQUIRE_FIPS` is set on a non-FIPS host (`Status::unmet`).
- **Reserved-header & trust-header bypasses**: Security-sensitive routing or policy metadata promoted from payloads must use reserved prefixes (`x-praxis-*`, `x-ext-protocol-*`, `x-ext-agent-*`). Other `x-ext-*` headers are **not** reserved and can be forged by external clients.
- **`SecurityClass::Security` pipeline bypass**: Register protective filters with `SecurityClass::Security` so branch-chain and `SkipTo` validation prevents untrusted traffic from routing around authentication, ACL, or rate-limit enforcement.

## Definition of Done

- Run `make fips-deps` (and `cargo test -p praxis-proxy-tls -p praxis-proxy-core`) to prove zero banned crates enter the FIPS dependency graph and TLS unit tests pass.
- Add negative security tests in `tests/security` covering spoofing, smuggling, untrusted certificates, or fail-closed startup behavior.
- Provide a working YAML configuration under `examples/configs/security/` or `examples/configs/protocols/tls-mtls-both.yaml` (plus `cargo xtask sync-example-readme --fix`) and an integration test when adding user-facing config keys.
