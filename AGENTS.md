# AGENTS.md

## Core Principles (CRITICAL)

**Less is more. The simplest solution is the best solution.** The action hierarchy for every change: **Delete > Replace > Add**.

1. **Solve at the owner**: Put behavior in the code path that owns or observes it. For fixes, never guard a symptom with a staleness check, initialization flag, skip-first-call branch, or `try/except` around broken logic; relocate the trigger and delete the wrong path. For features, extend the existing owner rather than creating a parallel abstraction.
2. **Search and reuse first**: Search the whole repository before creating a feature, component, helper, workflow, or utility. Reuse or adapt what exists, consolidate in-scope duplication in the shared owner, and delete duplicate paths. Three similar lines beat a helper nobody else calls.
3. **Delete and modify existing code before creating new code**: Bugfixes are net-negative by default unless deletion and relocation are demonstrably impossible. A new file must first prove it cannot fit cleanly in an existing owner.
4. **Keep scope minimal**: Implement only the simplest complete solution. Avoid impossible-state handling, speculative flags, compatibility shims, policy scaffolding, and unrelated cleanup. Tests are out of scope by default — rely on existing coverage and focused validation; only an uncovered, high-risk regression path justifies minimal new test code.
5. **Ship zero-regression, production-ready changes**: Understand what you remove instead of retaining broken code as insurance. Remove unused imports, functions, types, files, and comments; run relevant cleanup checks; and thoroughly debug and validate the changed owner. Do not break existing features or workflows unless the PR intentionally removes them with evidence.

**Review gate:** for every addition, the reviewer decides whether deleting or changing existing code would have fixed the problem instead — if it would, that is a blocking finding. A missing or thin PR description is never itself a finding.

NEVER push to `main`. NEVER force push. Always start work in a new git worktree (`git worktree add`) on a feature branch and open a PR — never edit the primary checkout directly, it may hold in-flight work.

## PR Workflow

After opening a PR:

1. Wait for the automated PR review and auto-format commit from Ultralytics Actions (`format.yml`), then pull and address every finding.
2. Review the full diff in-session against the Core Principles, performance, and the review gate above, then batch the fixes into one commit and push. After each round of bot or human commits, pull and resume the same reviewer on `<last-reviewed-sha>..HEAD` plus anything that delta could have invalidated. Repeat until the local head matches the live head.
3. Hand off or merge only on a clean final pass: one cold full-diff review returning LGTM with no findings, on a head that is still live at merge time.
4. Never fight other commits: Ultralytics Actions pushes auto-format and header commits, and multiple users may work on the same PR. `git pull --rebase` before pushing; never reset or revert commits you did not author.
5. After the PR merges, clean up: remove local worktrees and branches for it, then `git checkout main && git pull`.

## Commands

```bash
cargo build                                                          # default features: annotate, visualize
cargo test --no-default-features --features annotate,track           # as Windows CI runs the suite
cargo test --no-default-features --features annotate test_boxes_xyxy # one test by name filter
cargo clippy --all-targets --no-default-features --features annotate,track -- -D warnings
cargo fmt --all -- --check
cargo build -p ultralytics-inference --lib --no-default-features --target wasm32-unknown-unknown
cargo clippy -p ultralytics-inference-web --target wasm32-unknown-unknown -- -D warnings
cd web && npm ci && npm run build # wasm-pack + tsc
cargo run -- predict              # e2e smoke test, downloads yolo26n.onnx and images
```

- CI (`ci.yml`) runs on stable Rust; the MSRV is Rust 1.92 (edition 2024). Clippy runs with `-D warnings` per feature set: `annotate,track` (Ubuntu, Windows x64/arm64), `annotate,cuda,tensorrt`, `annotate,cuda-preprocess`, `annotate,openvino`, `annotate,openvino-native` (Ubuntu), `coreml,annotate` (macOS), `annotate,video` (Linux FFmpeg 7.1/8.0/9.0 containers), and the web crate on wasm32. A feature-gated change must lint under each set that enables it.
- `coverage` runs `annotate,video,visualize,track,openvino-native` plus the ignored OpenVINO and webcam tests; the self-hosted `cuda` job (same-repo PRs only) runs `annotate,cuda-preprocess` with `--include-ignored`.
- The first native build downloads ONNX Runtime binaries (`ort` `download-binaries`).

## Where to look

- CLI: `src/main.rs` (thin) → `src/cli/args.rs` (clap options, defaults from `InferenceConfig::DEFAULT_*`), `src/cli/predict.rs` (`predict` and `track`).
- Pipeline: `src/source.rs` → `src/preprocessing.rs` → `src/model.rs` (`YOLOModel`, ONNX Runtime session, configured by `InferenceConfig` in `src/inference.rs`) → `src/postprocessing.rs` → `src/results.rs` (mirrors the Ultralytics Python `Results` API). Tiling in `src/model/tiling.rs`, batching in `src/batch.rs`.
- Model metadata and auto-download: `src/metadata.rs`, `src/download.rs`. Devices/providers: `src/device.rs`; native OpenVINO IR: `src/openvino.rs`; fused CUDA preprocessing: `src/cuda_inference.rs`.
- Drawing: `src/annotate.rs`, `src/visualizer/`; saving: `src/io.rs`; OCR: `src/ocr.rs`.
- Tracking (`track` feature): `src/tracker/`, laid out like `ultralytics/trackers`; `byte_tracker.rs` holds the step BoT-SORT, OC-SORT, Deep OC-SORT and FastTrack share, `ultralytics_tracker.rs` (the default) is its own filter. Builds for wasm too.
- Browser: `crates/web` (`ultralytics-inference-web`, wasm32-only, `publish = false`, excluded from `default-members`) and the npm package `@ultralytics/yolo` in `web/` (`web/src/index.ts`).

## Conventions

- Lints are strict: the root crate's `[lints]` warns on clippy `all`/`pedantic`/`nursery`/`cargo`, `missing_docs` and `unsafe_code` (`crates/web` only the last two), CI promotes them to errors, and `src/lib.rs`/`src/main.rs` deny `dead_code`. Document every public item and delete unused code.
- Unit tests live inline in `src/`; integration tests in `tests/integration_test.rs`. Network, GPU, OpenVINO and webcam tests are `#[ignore]`d and run explicitly with `-- --ignored`; the plain suite passes offline because model-dependent tests skip when downloads fail.
- `docs/CUDA.md`, `docs/DGX.md` and `docs/OPENVINO.md` are rendered into rustdoc by `src/lib.rs` (`include_str!`), so their `rust,no_run` blocks compile as doctests. Ultralytics Actions adds license headers and formats Markdown with Prettier (`--tab-width 4` under `docs/`); don't add headers by hand.
- Versions move together: root `Cargo.toml`, `crates/web/Cargo.toml`, `web/package.json`, `Cargo.lock` and `web/package-lock.json`. On push to `main`, `publish.yml` tags `v{version}`, releases and runs `cargo publish --locked` when the version is not yet on crates.io, and `npm-publish.yml` publishes `@ultralytics/yolo` when it is not yet on npm, so merging a bump releases both.

## Pitfalls

- GPU/accelerator features (`cuda`, `tensorrt`, `coreml`, …) gate no public API; docs.rs builds only `annotate,visualize,video,track`.
- The core crate must keep compiling for `wasm32-unknown-unknown` with `--no-default-features`: native-only dependencies sit under `[target.'cfg(not(target_arch = "wasm32"))'.dependencies]`, so code using them needs the same `cfg`.
