# Contributing to litellm-rust

Thank you for your interest in contributing to litellm-rust!

## Development Setup

### Prerequisites

- Rust 1.88+ (check with `rustc --version`)
- Git

### Getting Started

```bash
# Clone the repository
git clone https://github.com/avivsinai/litellm-rust.git
cd litellm-rust

# Build
cargo build

# Run tests (no API keys needed - uses WireMock)
cargo test

# Lint
cargo clippy

# Format
cargo fmt
```

## Code Style

- Follow Rust conventions and idioms
- Run `cargo fmt` before committing
- Ensure `cargo clippy` passes without warnings
- Write tests for new functionality
- Use `thiserror` for error types
- Async with `tokio`

## Pull Request Process

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes
4. Run tests and linting (`cargo test && cargo clippy`)
5. Commit with a descriptive message
6. Push to your fork
7. Open a Pull Request

## Commit Messages

Use clear, descriptive commit messages:

- `feat: add Mistral provider support`
- `fix: handle empty choices in completion response`
- `docs: add streaming usage example`
- `refactor: extract retry logic into shared module`
- `test: add integration tests for Gemini video generation`

## Adding a New Provider

1. Create `src/providers/your_provider.rs` with `chat()`, `chat_stream()`, etc. following the pattern in `openai_compat.rs` or `anthropic.rs`. Start each request with `providers::request()`
2. Add the variant to `ProviderKind` in `src/config.rs` and its auth to `providers::request()`
3. Register default config in `router::default_provider_config()` and add `pub mod` in `src/providers/mod.rs`
4. Add dispatch arms in `src/client.rs` methods
5. Add WireMock-based tests in `tests/integration_providers.rs`
6. Update `data/provider_endpoints_support.json` if applicable

## Releasing

Cut a release from GitHub Actions: **Actions → Release request → Run workflow** on `main` with version `X.Y.Z`. Fill `CHANGELOG.md`'s Unreleased section first. That opens a `chore(release): vX.Y.Z` PR with squash auto-merge; after merge, `release.yml` runs the tests and `cargo publish --dry-run`, tags, publishes to crates.io, and creates the GitHub release.

You can still prepare a release locally from a clean, up-to-date `main`:

```bash
./scripts/release.sh 0.5.5
```

## Reporting Issues

When reporting issues, please include:

- Rust version (`rustc --version`)
- Operating system
- Steps to reproduce
- Expected vs actual behavior
- Relevant error messages

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
