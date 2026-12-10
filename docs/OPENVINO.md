# OpenVINO Models

`ultralytics-inference` runs native OpenVINO IR exports (`.xml` + `.bin`) on Intel CPUs, GPUs and NPUs through the opt-in `openvino-native` feature. Models load with `YOLOModel::load` and `--model`, the same way as ONNX.

## Enable

```toml
# Cargo.toml
[dependencies]
ultralytics-inference = { version = "0.0.68", features = ["openvino-native"] }
```

```bash
# build the CLI
cargo build --release --features openvino-native
```

Building needs no OpenVINO install. The runtime libraries are loaded when the first model opens.

## Requirements

- OpenVINO runtime (tested with 2026.4), installed with the official guide for [Linux](https://docs.openvino.ai/2026/get-started/install-openvino/install-openvino-linux.html), [Windows](https://docs.openvino.ai/2026/get-started/install-openvino/install-openvino-windows.html) or [macOS](https://docs.openvino.ai/2026/get-started/install-openvino/install-openvino-macos.html)
- For `xpu` or `npu`, an Intel GPU or NPU with its driver ([GPU setup][gpu], [NPU setup][npu]). macOS has the CPU device only.
- Rust 1.92+

`python -c "import openvino as ov; print(ov.Core().available_devices)"` lists the devices OpenVINO can see.

## Make the runtime findable

The loader looks for the OpenVINO C library (`libopenvino_c`) in this order:

1. `OPENVINO_INSTALL_DIR`, the OpenVINO install folder
2. `INTEL_OPENVINO_DIR`, set by the archive's `setupvars` script
3. The library path: `LD_LIBRARY_PATH` on Linux, `PATH` on Windows, `DYLD_LIBRARY_PATH` on macOS
4. Known install locations, so a system APT or YUM package needs no setup

For a pip or archive install, set one of them:

**Linux**

```bash
# pip: the wheel names the library libopenvino_c.so.<version>, so link the plain name beside it
libs=$(python -c "import openvino, os; print(os.path.dirname(openvino.__file__))")/libs
ln -sf "$libs"/libopenvino_c.so.* "$libs/libopenvino_c.so"
export LD_LIBRARY_PATH=$libs

# archive
source "/path/to/extracted-folder/setupvars.sh"
```

**Windows**

```bat
:: pip
for /f "delims=" %i in ('python -c "import openvino, os; print(os.path.dirname(openvino.__file__))"') do set "PATH=%i\libs;%PATH%"

:: archive
call "C:\path\to\extracted-folder\setupvars.bat"
```

**macOS**

```bash
# pip: the wheel names the library libopenvino_c.<version>.dylib, so link the plain name beside it
libs=$(python -c "import openvino, os; print(os.path.dirname(openvino.__file__))")/libs
ln -sf "$libs"/libopenvino_c.*.dylib "$libs/libopenvino_c.dylib"
export DYLD_LIBRARY_PATH=$libs

# archive
source "/path/to/extracted-folder/setupvars.sh"
```

## Export and run

```bash
yolo export model=yolo26n.pt format=openvino # add quantize=16, quantize=8, dynamic=True or batch=4
ultralytics-inference predict --model yolo26n_openvino_model --source bus.jpg --device xpu
```

```rust,no_run
use ultralytics_inference::{Device, InferenceConfig, YOLOModel};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config = InferenceConfig::new()
        .with_device(Device::Npu) // Cpu, Xpu(0) or Npu
        .with_threads(8); // CPU inference threads
    let mut model = YOLOModel::load_with_config("yolo26n_openvino_model", config)?;
    let results = model.predict("assets/bus.jpg")?;
    println!("{} results", results.len());
    Ok(())
}
```

The run prints `Using OpenVINO Runtime` when the native path is active.

## Good to know

- The export folder needs its `metadata.yaml` beside the `.xml` and `.bin`.
- Dynamic exports are pinned to a static shape, using `--imgsz` and `--batch`.
- The NPU runs at batch 1, and larger batches are split into single images.
- The export fixes the precision (FP32, FP16 or INT8), so `--quantize` has no effect and prints a warning.
- Devices take the PyTorch names Ultralytics uses: `cpu`, `xpu` for the Intel GPU (`xpu:1` is OpenVINO `GPU.1`) and `npu`. Other devices give an error. The older `intel:cpu`, `intel:gpu` and `intel:npu` names still work with a deprecation warning.
- With `--ocr`, the PaddleOCR text recognizer runs on the CPU, or on the detector's CPU or GPU when the build also has the `openvino` feature. On `npu` it runs on the CPU, since its input width changes with every crop.
- **Compiled model cache.** When the directory is writable, compiled models for `cpu` and `npu` are cached under `<model_dir>/.ov_cache/<model_stem>_<device>/` (shared by both `openvino-native` and the `openvino` ONNX Runtime EP) so repeat loads skip recompilation. `xpu` (Intel GPU) skips `.ov_cache/` because the GPU driver caches compiled kernels itself. Keep `.ov_cache/` between runs and add it to `.gitignore` (like `.trt_cache/`).
- Depth models skip the graph's final upsample and are resampled on the host. NPU depth values still differ from the CPU, an NPU precision limit also seen in Python.

[gpu]: https://docs.openvino.ai/2026/get-started/install-openvino/configurations/configurations-intel-gpu.html
[npu]: https://docs.openvino.ai/2026/get-started/install-openvino/configurations/configurations-intel-npu.html
