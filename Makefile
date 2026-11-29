# Dev tasks for the mixed Rust/Python package. Run from the repository root.

.PHONY: dev test fmt lint

dev:
	maturin develop --release

test:
	pytest -q

fmt:
	cargo fmt --all
	ruff format python tests

lint:
	cargo clippy --workspace --all-targets -- -D warnings
	# PyO3 bindings compile only with this feature.
	cargo clippy --workspace --all-targets --features extension-module -- -D warnings
	ruff check python tests
