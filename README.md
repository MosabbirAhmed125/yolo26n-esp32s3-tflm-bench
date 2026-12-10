# yolo26n-esp32-bench

Standalone `YOLO26n` mixed-precision (INT8/FP32) inference benchmark for the **ESP32-S3-WROOM-1 (N16R8)** using **Arduino IDE 2.x**.

This repository packages the self-contained `yolo26n_esp32_test` sketch (with embedded 192x192x3 float32 test inputs in `sample_data.h`, a bundled `src/TensorFlowLite_ESP32` runtime, and a custom 16 MB partition table), a one-time `-O3` compiler flag installer for Arduino ESP32, and folders for saved metrics, figures, and documentation.

## Repository Layout

```text
yolo26n-esp32-bench/
├── config/
│   ├── platform.local.txt          # -O3 optimization override for Arduino ESP32
│   └── copy_platform_flags.ps1     # Installs platform.local.txt into the latest esp32 core
├── firmware/
│   └── yolo26n_esp32_test/
│       ├── yolo26n_esp32_test.ino  # Standalone benchmark sketch
│       ├── model_data.h            # Embedded YOLO26n TFLite FlatBuffer model
│       ├── sample_data.h           # 4 embedded 192x192x3 float32 test samples
│       ├── partitions.csv          # Custom 16 MB partition table (10 MB app0 slot)
│       └── src/
│           └── TensorFlowLite_ESP32/  # Bundled TFLite Micro runtime (self-contained)
├── results/
│   ├── metrics/                    # Saved benchmark logs and metric tables
│   └── figures/                    # Plots and visual artifacts
└── docs/                           # Project documentation and paper materials
```

## Prerequisites

- **Hardware:** ESP32-S3-WROOM-1 (N16R8 — 16 MB Flash, 8 MB OPI PSRAM)
- **Software:** [Arduino IDE 2.x](https://www.arduino.cc/en/software) with the **esp32** board package by Espressif Systems installed via Boards Manager

## 1. One-Time `-O3` Compiler Flag Setup

Arduino ESP32 defaults to `-Os` (optimize for size). Run the PowerShell helper from the repository root to copy `config/platform.local.txt` (`-O3`) into your latest installed Arduino ESP32 hardware core directory:

```powershell
# Preview the source and destination paths without modifying files
.\config\copy_platform_flags.ps1 -WhatIf

# Install platform.local.txt into %LOCALAPPDATA%\Arduino15\packages\esp32\hardware\esp32\<version>\
.\config\copy_platform_flags.ps1
```

If your Arduino ESP32 core is in a non-default location, pass `-TargetHardwareDir`:

```powershell
.\config\copy_platform_flags.ps1 -TargetHardwareDir "<path-to-esp32-hardware-or-version-dir>"
```

**Verify installation:**
1. Confirm the script prints the destination path ending in `...\Arduino15\packages\esp32\hardware\esp32\<version>\platform.local.txt`, or check directly in PowerShell:
   ```powershell
   Get-Content "$env:LOCALAPPDATA\Arduino15\packages\esp32\hardware\esp32\*\platform.local.txt"
   ```
   You should see `compiler.optimization_flags=-O3` and `compiler.optimization_flags.release=-O3`.
2. **Restart Arduino IDE 2.x** if it was already open so it reloads `platform.local.txt`, then perform a **fresh compile/upload** (avoiding reused build cache) so stale object files compiled with `-Os` are rebuilt with `-O3`.

## 2. Arduino IDE 2.x Board & Build Configuration

1. Open `firmware/yolo26n_esp32_test/yolo26n_esp32_test.ino` in Arduino IDE 2.x.
2. Under **Tools**, configure the following settings:
   - **Board:** `ESP32S3 Dev Module`
   - **CPU Frequency:** `240MHz (WiFi)`
   - **Flash Mode:** `QIO 80MHz` (80 MHz QIO Flash)
   - **Flash Size:** `16MB (128Mb)`
   - **Partition Scheme:** `Custom` (automatically uses the sketch-local `partitions.csv` with a 10 MB `app0` slot)
   - **PSRAM:** `OPI PSRAM`
   - **USB CDC On Boot:** `Enabled` when using the native USB port, or `Disabled` when using the board's UART USB-to-Serial port (ensures Serial Monitor output at `115200` baud)
   - **Upload Mode:** `UART0 / Hardware CDC` (default)
   - **Erase All Flash Before Sketch Upload:** `Disabled` (default)
3. Click **Sketch -> Verify/Compile** (Ctrl+R) to confirm the firmware builds cleanly.

> **Bundled TFLite Micro:** `src/TensorFlowLite_ESP32` is included directly inside the sketch folder with sketch-relative `#include` paths, so no global `TensorFlowLite_ESP32` installation or library edits are needed.

## 3. Running on ESP32-S3 Hardware

1. Connect the **ESP32-S3-WROOM-1 (N16R8)** to your PC via USB.
2. In Arduino IDE 2.x, select the board's **COM port** under **Tools -> Port**.
3. Click **Upload** (Ctrl+U) to flash the sketch and custom partition table.
4. Open **Tools -> Serial Monitor** and set the baud rate to **`115200`**.
5. Reset the board if output has already scrolled past. The sketch waits 2 seconds at boot, runs one warm-up `Invoke()` pass on Sample 0, and then benchmarks all 4 embedded samples from `sample_data.h`.

### What to Verify in Serial Monitor

- **Optimization active:** `Compiler Opt  : -O2/-O3 (speed-optimized)` (confirms `platform.local.txt` took effect; `-Os` indicates the flag file was not loaded)
- **Model & memory allocation:**
  - `[MEM BOOT]` and `[MEM READY]` reporting free **Internal SRAM** and **PSRAM** (plus largest contiguous block)
  - `Model loaded  : ... bytes in OPI PSRAM (cached from Flash)`
  - `Tensor Arena  : <used> / <allocated> bytes used (region: OPI PSRAM)` (reported from `interpreter->arena_used_bytes()`)
- **Inference & benchmark summary:**
  - Per-sample detections (`Conf` and bounding box coordinates) and per-sample `Latency` in `ms`
  - `BATCH BENCHMARK SUMMARY` with `Samples Evaluated`, `Total Detections`, `Average Inference Time` (`ms`), and `Effective Throughput` (`FPS`)
- **Re-run without resetting:** Type `r` and press **Enter** in Serial Monitor to trigger another full batch pass.

## 4. Troubleshooting

- **`Partition Scheme -> Custom` not appearing or failing:** Confirm `partitions.csv` is present inside `firmware/yolo26n_esp32_test/` alongside `yolo26n_esp32_test.ino`, update to a recent Espressif `esp32` core if `Custom` is missing, and ensure **Flash Size** is set to `16MB (128Mb)`.
- **No output or garbled text in Serial Monitor:** Verify the active **COM port** under **Tools -> Port**, set Serial Monitor to **`115200` baud**, match **USB CDC On Boot** to the USB connector in use (`Enabled` for native USB, `Disabled` for UART bridge), press **RST** on the board, and check that the startup log prints `Compiler Opt  : -O2/-O3 (speed-optimized)`.

## 5. Results & Documentation

- **`results/metrics/`** — Saved serial benchmark logs, latency/memory measurements, and tabular metrics.
- **`results/figures/`** — Generated charts, latency comparisons, and visual outputs.
- **`docs/`** — Project documentation, notes, and paper/report drafts.
