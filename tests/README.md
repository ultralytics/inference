<a href="https://www.ultralytics.com"><img src="https://raw.githubusercontent.com/ultralytics/assets/main/logo/Ultralytics_Logotype_Original.svg" width="320" alt="Ultralytics logo"></a>

# Tests Directory (`tests/`)

This directory contains Rust integration tests for the Ultralytics inference crate. Keeping tests close to user-facing
behaviors helps ensure changes remain reliable and well-documented.

## 🧪 Overview

- Uses standard [Cargo tests](https://doc.rust-lang.org/cargo/guide/tests.html) with Rust's built-in test harness.
- Tests should be comprehensive, covering user-facing behavior, error handling, and edge cases.

## 🚀 Running Tests

Run the full suite from the project root:

```bash
cargo test
```

To generate code coverage locally (Linux recommended), use the same feature set as CI:

```bash
cargo llvm-cov --features annotate,video,visualize,track,openvino-native --workspace --html \
  --ignore-filename-regex '(src/visualizer/viewer\.rs|src/main\.rs|crates/web/)'
```

The `--ignore-filename-regex` matches CI: it drops code that host-side unit tests cannot exercise
(the GUI viewer window, the thin CLI entry point, and the wasm32-only web crate)
so the reported percentage reflects testable code.

CI also runs ignored tests that need a runtime or hardware it sets up. The OpenVINO tests need an OpenVINO runtime
(CI uses the pip one, see `docs/OPENVINO.md`) and export folders: `test_openvino_model_predicts` reads
`yolo export model=yolo26n.pt format=openvino` from `OPENVINO_TEST_MODEL`, and
`test_openvino_dynamic_depth_model_predicts` reads `yolo export model=yolo26n-depth.pt format=openvino dynamic=True`
from `OPENVINO_TEST_DEPTH_MODEL`. `test_webcam_source_reads_frames` needs a 640x480 camera at `/dev/video0`; CI loads
`v4l2loopback` and feeds it `ffmpeg`'s `testsrc`, and skips the test with a warning when the runner cannot provide the camera. Run them with `-- --ignored --exact <name>`.

## ✨ Contributing

We love contributions! If you find an issue or have an idea for improving the tests, please open an issue or submit a pull
request. See our [Contributing Guide](https://docs.ultralytics.com/help/contributing) for details.
