# AGENTS.md

This file provides guidance to AI coding agents (Claude Code, etc.) when working with code in this repository. CLAUDE.md is a symlink to this file.

`ultralytics-inference` (crates.io, AGPL-3.0) is the official Rust package for YOLO-family vision model inference — detection, instance and semantic segmentation, depth estimation, classification, pose, and oriented boxes — over ONNX Runtime, with image/video/webcam sources, annotation and visualization, the `ultralytics-inference` CLI, and a WebGPU/wasm build published as `@ultralytics/yolo` on npm. The supported floor is Rust 1.92 (edition 2024).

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
# Build (native; default features = annotate + visualize)
cargo build

# Run all tests as CI does on Windows (Linux runs them in the coverage job; macOS CI uses "coreml,annotate")
cargo test --no-default-features --features annotate,track

# Run one test by name filter (add -- --ignored --exact for the network e2e tests)
cargo test --no-default-features --features annotate test_boxes_xyxy

# Lint exactly as CI (ci.yml `test` job; macOS swaps in "coreml,annotate")
cargo clippy --all-targets --no-default-features --features annotate,track -- -D warnings

# Format (checked with --check in ci.yml)
cargo fmt --all

# Wasm checks (ci.yml `wasm` job)
cargo build -p ultralytics-inference --lib --no-default-features --target wasm32-unknown-unknown
cargo clippy -p ultralytics-inference-web --target wasm32-unknown-unknown -- -D warnings

# npm package build (wasm-pack + tsc)
cd web && npm ci && npm run build

# Fastest end-to-end smoke test (auto-downloads yolo26n.onnx and sample images)
cargo run -- predict
```

- CI matrix (`ci.yml`): `test` on ubuntu/macos/windows (ubuntu lints `annotate,track` and leaves its tests to `coverage`, lints and tests `annotate,cuda,tensorrt`, and lints `annotate,openvino`, `annotate,openvino-native` and `annotate,cuda-preprocess`; macOS uploads its CoreML test coverage); `cuda` on the self-hosted GPU runner (same-repo PRs only; runs `annotate,cuda-preprocess` coverage with `--include-ignored`); `test-video` in FFmpeg 7.1/8.0/9.0 Linux containers (`--features annotate,video`); video builds on macOS (Homebrew FFmpeg 9) and Windows (FFmpeg 8.1/9.0); `wasm`; `coverage` (adds `openvino-native`, and runs the ignored OpenVINO tests on a pip OpenVINO runtime with fresh `yolo26n` detect and dynamic `yolo26n-depth` exports and `test_webcam_source_reads_frames` on a `v4l2loopback` camera fed by `ffmpeg`, skipped with a warning when the runner cannot provide the camera) uploads to Codecov; `.github/codecov.yml` carries every flag forward so commits that skip a job keep its coverage.
- First native build downloads ONNX Runtime binaries (ort `download-binaries` feature), so builds need network once.

## Architecture

Rust workspace with two crates plus an npm wrapper, all versioned together from the root `Cargo.toml`:

- Root crate `ultralytics-inference`: YOLO inference library (`src/lib.rs`) and CLI binary (`src/main.rs`, thin wrapper over `src/cli/`). Pipeline: `source.rs` (images/dirs/globs/video/webcam) → `preprocessing.rs` (fused LUT letterbox) → `model.rs` (`YOLOModel`, the ONNX Runtime session via `ort`, configured by `inference.rs`'s `InferenceConfig`) → `postprocessing.rs` → `results.rs` (`Results`/`Boxes`/`Masks`/`Keypoints`/`Probs`/`Obb`/`SemanticMask`/`DepthMap`/`Speed`, mirroring the Ultralytics Python API). `model.rs` reads embedded ONNX metadata (`metadata.rs`) and auto-downloads known YOLOv8/YOLO11/YOLO26 models and sample images (`download.rs`).
- `src/tracker/` (`track` feature): the Ultralytics trackers, one file each like `ultralytics/trackers` (`byte_tracker.rs` holds the shared step, `bot_sort.rs`, `oc_sort.rs`, `deep_oc_sort.rs`, `fast_tracker.rs` and `track_tracker.rs` add to it; `ultralytics_tracker.rs` is its own filter, motion only since ONNX has no detector features), with `config.rs`, `kalman_filter.rs`, `matching.rs`, pure-Rust sparse optical flow GMC (`gmc.rs`) and ONNX ReID (`reid.rs`); Ultralytics Tracker is the default as in Ultralytics; `YOLOModel::track` keeps a `Tracker` between calls like `model.track(persist=True)`, `Tracker::update` takes each frame's `Results` and, for TrackTrack on NMS models, its loose-NMS `Results`, and the `track` CLI command runs it. It also builds for wasm without `reid.rs`, so `crates/web` tracks ONNX and LiteRT results behind the npm `track()`.
- `crates/web` (`ultralytics-inference-web`, `publish = false`): wasm32-only WebGPU bindings via `ort-web`. Excluded from `default-members`, so plain `cargo build`/`cargo test` from the root skip it; it only builds for `--target wasm32-unknown-unknown`.
- `web/`: npm package `@ultralytics/yolo` — TypeScript wrapper (`web/src/index.ts`) over the wasm-pack output of `crates/web`, with an optional LiteRT.js backend for `.tflite` models.
- GPU/accelerator features (`cuda`, `tensorrt`, `coreml`, …) gate no public API; docs.rs builds with `annotate,visualize,video,track` only (see `[package.metadata.docs.rs]`).

## Conventions

- Every source file starts with the `// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license` header — Ultralytics Actions adds them automatically; don't add or revert manually.
- Ultralytics Actions (`format.yml`) also runs prettier (YAML/JSON/Markdown), and codespell on PRs; expect bot commits on your PR branch. Format markdown exactly as the bot does, never with unpinned defaults: `npx prettier@3.8.5 --print-width 120 --write`, adding `--tab-width 4` for `docs/**/*.md`.
- Lints are strict: clippy `all`/`pedantic`/`nursery`/`cargo` plus `missing_docs` and `unsafe_code` warn in the root crate's `[lints]` (`crates/web` sets only the latter two; CI promotes all to errors with `-D warnings`), and `src/lib.rs`/`src/main.rs` deny `dead_code` — document all public items and delete unused code.
- Unit tests live inline in `src/` modules; integration tests in `tests/integration_test.rs`. The e2e tests that download models/images (e.g. `test_run_prediction_e2e`) are `#[ignore]`d — run them explicitly with `-- --ignored`; macOS CI runs `test_coreml_model_loads_and_warms_up` this way, and the `coverage` job runs the OpenVINO and webcam tests. The plain suite passes offline: `src/batch.rs` and the default-source, tracking, segmentation and ReID tests in `tests/integration_test.rs` skip when their models cannot be downloaded (the last three build only with `track` and `video`, so they run in the `coverage` job), and `src/annotate.rs` renders without labels until `Arial.ttf` is cached under `dirs::config_dir()/Ultralytics/`.
- Version bumps update root `Cargo.toml`, `crates/web/Cargo.toml`, `web/package.json`, and both lockfiles together (`publish.yml` runs `cargo publish --locked`). On push to main, `publish.yml` tags `v{version}`, creates the GitHub release, and publishes to crates.io when that tag is missing, and `npm-publish.yml` publishes `@ultralytics/yolo` when that version is missing from npm, so merging a bump releases both.
