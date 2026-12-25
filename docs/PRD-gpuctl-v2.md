# PRD: `gpuctl` v2 — Architecture, Performance & UX Overhaul

- **Status:** Draft
- **Baseline:** `v1.3.0` (`cd233be`)
- **Date:** 2026-12-24
- **Scope:** Core reliability & daemonized fan control, multi-vendor/multi-GPU backends, inference-aware thermal & power management, performance engineering, and terminal UX overhaul.
- **Related docs:** [LAYOUTS-AND-GPU-SUPPORT.md](LAYOUTS-AND-GPU-SUPPORT.md), [CHANGELOG.md](../CHANGELOG.md)

---

## 1. Executive Summary

`gpuctl` already delivers a fast, zero-bloat Textual dashboard for AMD GPU fan control and live `llama.cpp` / Strata inference telemetry, with initial NVIDIA support added in `v1.3.0`. However, inspecting `v1.3.0` exposes five structural ceilings that limit reliability, responsiveness, hardware compatibility, and daily operator ergonomics:

1. **Fan curves die when the TUI closes** and rely on caching plaintext sudo passwords in memory + writing temporary askpass scripts.
2. **NVIDIA fan curves are actively broken** (`junction_c=None` triggers unconditional 100% emergency fan speed), NVIDIA polling forks `nvidia-smi` up to 4× per cycle, and discovery is single-GPU / first-card-wins (picking an iGPU over a dGPU on hybrid systems).
3. **Hidden UI-thread I/O and unnecessary per-tick work** burn CPU and cause periodic input stalls (synchronous cgroup/HTTP calls on the event loop, O(N) scans over 7,210-sample deques, ~40 `query_one()` calls/tick, full-history `RequestTable` string rebuilds when idle, and redrawing hidden layout widgets).
4. **The UI is mostly read-only and single-metric** — the big graph only plots temperature, fan curves can only be edited by hand in JSON, process rows lose cursor/scroll on every refresh, and critical freeze signals (memory PSI, zram, MoE offload pressure) are missing.
5. **Configuration and personal host paths are scattered** across repo-root dotfiles and hardcoded `/sys/fs/cgroup/.../user-1000.slice` / `~/Documents/AI/...` strings with no standard Python packaging.

`gpuctl` v2 transforms the tool from a single-card, TUI-bound monitor into a **daemon-capable, multi-GPU, low-overhead thermal & LLM-inference cockpit** with sub-10ms frame times and first-class operator ergonomics.

---

## 2. Success Metrics & Non-Goals

### Target SLOs

| Metric | `v1.3.0` Baseline | `v2.0` Target |
|---|---|---|
| Idle TUI CPU usage (2s probe, 500+ requests in history) | High spikes on full table/tile/chart rebuilds | **< 1.5% single-core CPU** |
| Event-loop max block time (p99) | Up to **15,000 ms** (`GateModal.action_unload`) / **5–30 ms** (`engine_ram`) | **< 5 ms** (zero sync disk/net I/O on UI thread) |
| NVIDIA telemetry poll latency | ~50–200 ms per `nvidia-smi` fork (up to 4×/cycle) | **< 1 ms** (persistent in-process NVML) |
| Frame render time (`_refresh_dashboard` + `_update_graph`) | Full rebuild of hidden + visible widgets & 7,210-sample scans | **< 4 ms** (dirty-checked, visible-only, O(log N) slice) |
| Fan curve uptime across TUI exit / SSH disconnect | **0%** (resets to firmware auto on exit) | **100%** (via optional `gpuctld` daemon or `gpu_od`) |
| Supported GPUs without manual patches | RDNA2 primary; NVIDIA curve broken; single card only | **Multi-GPU AMD (Polaris–RDNA4 + APU) & NVIDIA (Pascal–Blackwell)** + monitor-only mode |

### Non-Goals

- **No core/memory overclocking or undervolting writes** (`pp_od_clk_voltage` stays out of scope; safe hardware-bounded power caps *are* in scope).
- **No heavy plotting or web-stack dependencies** (no matplotlib, numpy, or Electron; stay lean on Python stdlib + Textual/Rich + optional `ctypes`/NVML).
- **No mandatory daemon** — running `./run.sh` or `gpuctl` standalone with zero setup must continue to work out of the box.

---

## 3. Current-State Technical Audit (`v1.3.0`)

Every item below was verified against `HEAD` (`cd233be`):

| Category | Defect / Bottleneck | Exact Location |
|---|---|---|
| **Correctness (P0)** | NVIDIA fan curve always triggers emergency 100%: `NvidiaHwmonSource.read_sample()` returns `junction_c=None`, while `FanCurveController.step()` sets `emergency = readings.get("junction") is None or ...` and `DEFAULT_PROFILES` only map `junction`/`mem`. | `gpuctl/hwmon.py:458-460`, `gpuctl/fancurve.py:66-108,264` |
| **Correctness (P1)** | Single-GPU first-match discovery latches onto AMD iGPU instead of discrete NVIDIA/AMD GPU; `NvidiaHwmonSource.try_discover()` hardcodes `out[0]` / `gpu_index=0`. | `gpuctl/hwmon.py:165-177,374-394` |
| **Correctness (P1)** | `HwmonSource.link` caches `current_link_speed` / `current_link_width` once forever, so PCIe Gen1→Gen4 wake-ups under load never update. | `gpuctl/hwmon.py:210-227` |
| **Correctness (P1)** | AMD power reads only `power1_average`, missing `power1_input` on RDNA3+ / newer kernels. | `gpuctl/hwmon.py:297-325` |
| **Security / Lifecycle** | Fan curve terminates on TUI exit/SSH drop; plaintext `self.sudo_password` cached in RAM; askpass script written to `$XDG_RUNTIME_DIR` on every manual write. | `gpuctl/app.py:334,1108-1152`, `gpuctl/privileged.py:58-162,295-388` |
| **Perf (UI Stall)** | `HostPanel._ram_line()` runs `gatelock.engine_ram()` synchronously during paint (walking cgroups + `/proc/<pid>/status`). | `gpuctl/dashboard.py:1466-1480` |
| **Perf (UI Stall)** | `GateModal.refresh_info()`, `action_unload()` (15s timeout), and `action_restart_now()` perform synchronous `urllib.request.urlopen` on the event loop. | `gpuctl/screens.py:275-352` |
| **Perf (CPU)** | `TileGrid.update_tiles()` and `_update_graph()` linearly scan full 7,210-element deques every tick and update hidden layout tiles (`.layout-classic-only` / `.layout-focus-only` / hidden `TileGrid`). | `gpuctl/dashboard.py:557-579`, `gpuctl/app.py:558` |
| **Perf (CPU)** | `Tile.update_tile()` runs ~4–5 `query_one()` lookups per tile (~40/tick); `RequestTable.update_records()` rebuilds the entire session's Rich `Text` even when `records` is unchanged. | `gpuctl/dashboard.py:216-253,1227-1269` |
| **Perf (CPU)** | `graphs.py` `_plot()` runs an O(N) sorted-check on already-monotonic deques, allocates a fresh `_Palette` (discarding style cache) and inner closures every frame, with no dirty-frame cache on `ChartView`/`Sparkline`. | `gpuctl/graphs.py:290-364,688-784` |
| **Perf (Forks/IO)** | NVIDIA polling forks `nvidia-smi` on every poll, every 1s `_curve_tick`, and twice per `_scan_nvidia` even though `privileged.py` already calls `libnvidia-ml.so.1` via `ctypes`. `_http_json()` opens a fresh TCP socket per poll (no keep-alive). | `gpuctl/hwmon.py:396-412`, `gpuctl/gpu_processes.py:299-364`, `gpuctl/llama.py:151-168`, `gpuctl/app.py:1120` |
| **UX** | `ProcessPanel` calls `table.clear()` on every refresh, destroying cursor/scroll; `#control-bar` duplicates `Footer()` and wastes 3–4 vertical rows; no freeze (`Space`), help (`?`), filter (`/`), request detail (`Enter`), curve editor, or theme/glyph switching. | `gpuctl/widgets.py:60-87`, `gpuctl/app.py:373-383` |
| **Portability** | Hardcoded `user-1000.slice/.../llama-swap.service` and `~/Documents/AI/models/strata-ops/restart-now.sh`; repo-root dotfiles (`.gpuctl_*`); no `pyproject.toml`; 11 untracked `*.bak-*` files. | `gpuctl/gatelock.py:88-96`, `gpuctl/app.py:72-74`, `gpuctl/fancurve.py:43` |

---

## 4. Functional Requirements

### 4.1 Pillar 1 — Decoupled Privileged Control (`gpuctld` & Passwordless Operation)

**Goal:** Fan curves survive closing the TUI/SSH/reboot, with zero plaintext password storage or per-write `sudo -A` scripts.

- **FR-1.1 Optional Root Daemon (`gpuctld`):**
  - Provide a minimal, zero-dependency systemd service (`gpuctld`) listening on `/run/gpuctl/control.sock` (group-owned by `gpuctl`, mode `0660`).
  - Protocol: compact newline-delimited JSON RPC (`get_status`, `set_profile`, `set_curve`, `set_fan_pct`, `set_auto`, `set_power_cap`, `subscribe_telemetry`).
  - The daemon owns the 1s `FanCurveController` loop (per GPU) and restores firmware auto on clean stop or unhandled crash (`atexit` + `SIGTERM`/`SIGINT`/`SIGHUP`).
  - `gpuctl` auto-detects `/run/gpuctl/control.sock` on startup and attaches as a thin client; when absent, it falls back seamlessly to the existing in-process helper.
- **FR-1.2 Optional `udev` Rule for Passwordless AMD Writes:**
  - Ship an example `99-gpuctl.rules` + `gpuctl install-udev` helper that grants group `gpuctl` write permissions on `pwm1`, `pwm1_enable`, `power1_cap`, and `gpu_od/fan_ctrl/*`, enabling zero-sudo standalone mode on AMD without even running a daemon.
- **FR-1.3 Hardened Fallback Helper:**
  - When falling back to `sudo`, keep **one** long-lived `RootFanHelper` process accepting structured commands (`auto`, `manual`, `pwm <0-255>`, `power_cap <uW>`) instead of spawning a new `sudo -A -k` + askpass temp file on every keypress, and clear `self.sudo_password` from memory immediately after helper startup.
- **FR-1.4 One-Shot CLI Subcommands:**
  - `gpuctl status [--json] [--gpu N]`
  - `gpuctl profile <quiet|balanced|cool>`
  - `gpuctl fan <auto|0-100>`
  - `gpuctl power-cap <watts|default>`

---

### 4.2 Pillar 2 — Unified `GpuBackend`, Direct NVML, Multi-GPU & Full AMD Coverage

**Goal:** Treat AMD (Polaris through RDNA4 + APUs), NVIDIA (Pascal through Blackwell), multi-GPU rigs, and GPU-less hosts as first-class citizens.

- **FR-2.1 `GpuBackend` Protocol & Capability Flags (`gpuctl/backends/`):**
  - Replace `HwmonSource` + `NvidiaHwmonSource(is_nvidia=True)` inheritance with a clean `GpuBackend` protocol (`backends/base.py`, `backends/amd_hwmon.py`, `backends/nvidia_nvml.py`, `backends/null.py`):
    - `discover() -> list[GpuDevice]`
    - `read_sample() -> Sample`
    - `read_link() -> PcieLink` (live-refreshed, not frozen at startup)
    - `limits() -> GpuLimits`
    - `processes() -> list[GpuProcess]`
    - `capabilities: GpuCapabilities` (`fan_mode: Literal["pwm", "od_curve", "nvml", "none"]`, `power_cap_write: bool`, `sensors: frozenset[str]`, `has_gtt: bool`, `has_fan_rpm: bool`, `has_throttle_reasons: bool`).
  - UI controls automatically hide or show a clear reason when a capability is absent (e.g., laptop EC-locked fan or fanless APU).
- **FR-2.2 Sensor-Aware Fan Curves (Fixes NVIDIA Emergency-100% Bug):**
  - `FanCurveController` accepts `primary_sensor` (default `"junction"` if supported by `capabilities.sensors`, else `"edge"`).
  - Emergency 100% triggers only when `primary_sensor` is missing or *any* present sensor is within `emergency_margin_c` of its `temp_crit`.
  - Ship default `"edge"` fallback curves in `DEFAULT_PROFILES` alongside `"junction"` and `"mem"` so NVIDIA and older AMD (Polaris) cards get sensible curves immediately.
- **FR-2.3 Persistent In-Process NVML Reader (`backends/nvidia_nvml.py`):**
  - Replace `nvidia-smi` subprocess calls in both `hwmon.py` and `gpu_processes.py` with a persistent `ctypes.CDLL("libnvidia-ml.so.1")` handle initialized once per backend lifecycle (with graceful fallback if NVML is unavailable).
  - Read: GPU/mem utilization, VRAM `_v2` (including reserved), temperature + real thermal thresholds, power draw/cap/constraints, graphics/mem clocks, per-fan speed % + min/max fan speed, live PCIe gen/width + RX/TX throughput (`nvmlDeviceGetPcieThroughput`), clock throttle reasons (`nvmlDeviceGetCurrentClocksEventReasons`), and per-process VRAM + SM utilization (`nvmlDeviceGetProcessUtilization`).
- **FR-2.4 AMD Generation Parity (`backends/amd_hwmon.py`):**
  - Power fallback: read `power1_average`, falling back to `power1_input` (RDNA3+ / newer kernels).
  - RDNA3/RDNA4 native curve support (`device/gpu_od/fan_ctrl/fan_curve` + zero-RPM files) when overdrive bit `0x4000` is enabled (`fan_mode="od_curve"` — hardware runs the curve itself, no 1s write loop needed).
  - Optional binary `device/gpu_metrics` parser (v1.x/v2.x/v3.x) for throttle status flags and APU telemetry (unknown revisions silently skipped).
  - APU memory presentation: when `vram_total < 2 GiB` and GTT is large, treat GTT as primary memory and surface TTM `pages_limit`.
- **FR-2.5 Multi-GPU Discovery, Picker & Monitor-Only Fallback:**
  - Discover **all** AMD and NVIDIA GPUs; default selection prefers discrete GPUs with the highest VRAM (never silently picking a fanless iGPU over a dGPU).
  - Add `--gpu <index|pci-slot>` CLI flag, live GPU cycling (`Tab` / `Shift+Tab` or `1..N` in hardware bar), and an optional compact multi-GPU header/SMI bar (1 line per card) for split-model rigs.
  - When no supported GPU exists, launch in **monitor-only mode** (host CPU/RAM/PSI + inference panels + one-line banner) instead of halting on `HwmonMissingApp`.

---

### 4.3 Pillar 3 — Safe Power Caps & Inference-Aware Thermal Automation

**Goal:** Connect `gpuctl`'s unique combination of hardware telemetry and LLM inference state into measurable noise/power/speed wins.

- **FR-3.1 Hardware-Bounded Power Limits:**
  - Support setting `power1_cap` (AMD, microwatts) and `nvmlDeviceSetPowerManagementLimit` (NVIDIA, milliwatts), strictly clamped to hardware `[power_cap_min, power_cap_max]`, plus a one-key reset to stock `power_cap_default`.
  - Allow each fan profile (`quiet` / `balanced` / `cool`) to specify an optional `power_cap_w` (e.g., `quiet` = 220 W + quiet fan curve; `cool` = stock cap + steep curve), applied atomically when switching profiles.
- **FR-3.2 Inference-Aware Pre-Cooling & Idle Relaxation:**
  - Optional profile setting `prefill_boost_pct` / `prefill_min_tokens` (e.g., when `LlamaMonitor` detects active prompt prefill > 4K tokens, pre-ramp fan by +10–15% immediately before junction temp spikes, then hand back smoothly to normal curve hysteresis once `decode` finishes and slots go idle).
- **FR-3.3 Inference Energy Efficiency Metrics:**
  - Compute per-request and live **`tok/s per Watt`** and **`Joules / 1K output tokens`** by integrating `Sample.power_w` over each request's decode window—allowing direct A/B comparison of power caps and quantizations.

---

### 4.4 Pillar 4 — System Stability (PSI Freeze Early Warning), MoE Telemetry & Persistence

**Goal:** Catch memory-exhaustion freezes *before* the desktop locks up, expose MoE offload bottlenecks, and keep telemetry useful across restarts.

- **FR-4.1 Memory Pressure & Freeze Early-Warning (`HostPanel`):**
  - Poll `/proc/pressure/memory` (`some` / `full` avg10/avg60), `zram` used/compressed ratio, `MemFree` vs page cache vs anon (never mislabeling `MemAvailable` as "free" when expert weights sit in page cache), and cgroup `memory.current` / `memory.max` (`anon` vs `file`).
  - Visual alert: highlight border/bar amber when PSI `full > 5%`, pulsing/solid red + toast (and optional webhook/command hook) when PSI `full > 20%` for ≥10 s.
- **FR-4.2 MoE Expert Cache & Offload Metrics:**
  - When Strata exposes MoE fields (`hit_rate`, `pcie_share`, `ram_blobs`, `file_blobs`, `file_mb`), display a dedicated compact strip alongside model-drive NVMe read MB/s and MB/token.
- **FR-4.3 Persistent Ring-Buffer & Machine-Readable Export:**
  - Optional lightweight local SQLite/JSONL ring buffer under `~/.local/state/gpuctl/metrics.db` (e.g., last 24h downsampled) so opening `gpuctl` immediately populates the `15m` / `1h` graphs instead of starting blank.
  - Add `gpuctl --json` (NDJSON stdout stream of `Sample` + `HostSample` + `InferenceSnapshot`) and optional `--metrics-port <port>` Prometheus `/metrics` endpoint.
- **FR-4.4 Pluggable Inference Backends:**
  - Clean provider interface in `gpuctl/inference/` supporting `llama.cpp`, `Strata`, `vLLM` (`/metrics`), and `Ollama` (`/api/ps`).

---

## 5. Performance Optimization Plan

Every optimization below targets an observed hot path in `v1.3.0`:

### 5.1 Zero Synchronous I/O on the Textual Event Loop (P0)
1. **Move `gatelock.engine_ram()` into `_host_poll_worker`:**
   - Currently invoked synchronously inside `HostPanel._ram_line()` ([dashboard.py:1480](../gpuctl/dashboard.py#L1480)) on every dashboard paint.
   - Attach `engine_ram: EngineRam | None` directly to `HostSample` inside `HostSource.read_sample()` on the worker thread.
2. **Move all `GateModal` HTTP/subprocess operations off the UI thread:**
   - Convert `GateModal.refresh_info()`, `action_unload()`, and `action_restart_now()` ([screens.py:275-352](../gpuctl/screens.py#L275-L352)) to `@work(thread=True, exclusive=True)` workers with a non-blocking spinner/status line so a slow unload (15s timeout) or unreachable gate never freezes the TUI.
3. **Move `HwmonSource.link` refresh into `_gpu_poll_worker`:**
   - Refresh `PcieLink` inside the GPU worker thread (e.g., every 5s or on `gpu_busy_pct` transitions) and carry it on `Sample` (or `PollUpdated`) so it is both live and off the UI thread.

### 5.2 Eliminate Redundant Polling, Forks & Socket Churn (P0/P1)
4. **In-process NVML replacing `nvidia-smi` forks:**
   - Eliminates 2–4 subprocess spawns per poll cycle on NVIDIA (~100–400 ms CPU/wall time → <1 ms).
5. **Share fresh GPU samples with `_curve_tick()`:**
   - `_curve_tick()` ([app.py:1120](../gpuctl/app.py#L1120)) currently performs its own independent `read_sample()` every 1s even when `_gpu_poll_worker` just read a sample <500ms ago.
   - Reuse the latest sample if `now - latest.t < 0.75 * CURVE_INTERVAL_S`; only trigger an extra read when `probe_interval_ms > 1000`.
6. **HTTP Keep-Alive connection pooling in `llama.py` & `gate_clients.py`:**
   - Replace per-poll `urllib.request.urlopen()` ([llama.py:151-168](../gpuctl/llama.py#L151-L168)) with a persistent `http.client.HTTPConnection` pool (reconnecting transparently on EOF/error) to eliminate repeated TCP handshake + ephemeral port churn at 500ms probe rates.
7. **Adaptive background polling:**
   - Pause `/proc` GPU process scans (`_scan_processes`) and gate-table polls whenever `ProcessPanel` is hidden (`show_processes=False`, already partly gated — enforce strictly across all auxiliary panels and hidden tabs).

### 5.3 Algorithmic & Rendering Hot-Path Optimizations (P1)
8. **O(log N) / reverse-walk window slicing on `samples` & `host_samples`:**
   - Replace full-deque list comprehensions (`[s for s in samples if now - s.t <= span]` in [dashboard.py:567-568](../gpuctl/dashboard.py#L567-L568) and [app.py:558](../gpuctl/app.py#L558)) with a reverse-walk helper from the right of the monotonic deque (touching ~60 items for a 2m sparkline instead of 7,210 — **>100× fewer iterations**).
9. **Visibility-gated widget updates & cached DOM child references:**
   - In `TileGrid.update_tiles()` ([dashboard.py:557-579](../gpuctl/dashboard.py#L557-L579)):
     - Short-circuit immediately when `TileGrid.display` is `False` (`i` toggled off).
     - Only update `HeroStrip` + `fan` in `focus` layout and `speed-classic` in `classic` layout (stop computing/rendering hidden tiles every tick).
   - Cache child widget handles (`self._val`, `self._sub`, `self._spark`, `self._bar_w`, `self._range`) in `Tile.on_mount()` / `HeroCard.on_mount()` / `Meters.on_mount()` / `GpuCtlApp.on_mount()` to eliminate **~40–60 `query_one()` CSS selector scans per tick**.
10. **Dirty-checking across `RequestTable`, `ProcessPanel`, `Tile`, and `ChartView`:**
    - `RequestTable.update_records()` ([dashboard.py:1227](../gpuctl/dashboard.py#L1227)): compare an immutable version/signature `(len(records), records[0] if records else None, self.detail, width)` before rebuilding the full Rich `Text`; when unchanged (idle server), **0 work**. For long sessions (>200 rows), render lazily/windowed or cache formatted completed rows (since completed `RequestRecord`s are immutable!).
    - `Tile.update_tile()`: only call `.update()` on `tile-range` when `(low, high)` actually changed.
    - `ChartView` & `Sparkline` ([graphs.py:688-784](../gpuctl/graphs.py#L688-L784)): cache the rendered `Text` keyed by `(width, height, snapped_x_range, y_range, last_point_fingerprint, thresholds)`. On slow-changing windows (e.g., `15m` / `1h` where 1 column = 10–40 seconds), skip `_plot()` entirely until a bucket value or snapped edge changes!
11. **`graphs.py` micro-optimizations:**
    - Add a `presorted: bool = True` fast path to `_plot()` ([graphs.py:290](../gpuctl/graphs.py#L290)) so monotonic time-series skip the per-frame `any(points[i][0] > points[i+1][0] ...)` scan.
    - Cache `_Palette` instances by `(tuple(series_colors), fade_rows, edge_dim)` across frames so Rich `Style` and RGB interpolation lookups are reused instead of rebuilt every frame.
    - Hoist the inner `band()` closure out of `for column in range(columns)` and pre-allocate per-series heights without per-column tuple-sort overhead for 1–3 series.

---

## 6. UX & Ergonomics Improvements

### 6.1 Layout Efficiency & Discoverability
- **UX-1 Reclaim Vertical Real Estate:**
  - Remove the redundant bordered `#control-bar` ([app.py:373-383](../gpuctl/app.py#L373-L383)) that duplicates Textual's `Footer()` (reclaiming 3–4 vertical rows directly for the chart & request list on 80×24 and laptop terminals).
  - Keep `Footer()` concise with primary actions, and add **`?` / `F1` Help & Metric Glossary Modal** listing all keybindings (grouped by Fan / Views / Navigation / Gate) plus plain-English metric definitions (`RD/S`, `TOK/S`, `GAP`, `GTT`, `PSI`, `J/1K`).
- **UX-2 Freeze Screen (`Space`):**
  - Pressing `Space` freezes all visual updates (showing a clear `FROZEN` badge in the header/status strip) while background sampling, fan curve control, and session logging continue uninterrupted. Pressing `Space` again snaps smoothly back to live.
- **UX-3 Configurable Layout Presets & Box Toggles:**
  - Keep `1 Focus` and `2 Classic` as defaults; add `3 Compact SMI` (1-line-per-GPU + big requests, ideal for 80×24 or multi-GPU SSH) and `4 Thermal/Fan` (big multi-metric chart + curve preview + fan/power controls).
  - Allow per-panel visibility toggles and user-defined presets in `~/.config/gpuctl/config.toml`.

### 6.2 Interactive Observability
- **UX-4 Switchable Multi-Metric Main Chart + Event Markers:**
  - Let the main `ChartView` cycle/select metric views via toolbar buttons or keys (`!` / `m` menu or `f1`-`f4` / `<` `>`):
    1. **Temperatures + Fan % overlay** (edge, junction, mem + subtle fan duty curve)
    2. **Power + Clocks** (watts vs cap + sclk/mclk + throttle markers)
    3. **VRAM / GTT + GPU/Mem Busy %** (optionally mirrored above/below center line)
    4. **Inference Throughput** (decode & prefill `tok/s` + context fill)
  - Render vertical annotation ticks on the X-axis for **model swaps**, **thermal/power throttling**, and **emergency fan triggers**.
- **UX-5 Request Gantt Timeline & Selectable Request Inspector:**
  - Add a third mode to `RequestTable` (`r` cycles: `compact` → `phases` → `timeline` Gantt bar showing `read` / `gen` / `gap` / `swap` proportions so tool-call idle gaps pop visually).
  - Make `RequestTable` focusable/selectable (`↑`/`↓`, `Enter` opens a **Request Detail Modal** with every field: prompt/reused/read/output tokens, TTFT, read/decode speed, energy J/1K, MoE hit rate, model, client, session).
  - Add `/` live text filter across both `RequestTable` and `ProcessPanel` (filter by model, client, status, or process name).

### 6.3 Interactive Hardware Control
- **UX-6 In-TUI Visual Fan Curve Editor (`e`):**
  - Open a modal plotting the active profile's curves on the existing `graphs.py` canvas:
    - Shows temperature vs fan % curve, hysteresis band, `min_spin_pct` floor, emergency margin line, and a **live moving crosshair** at `(current_temp, current_pct)`.
    - Keyboard editing: `Tab` switches sensor (`junction` / `mem` / `edge`), `←`/`→` selects/moves breakpoint temp, `↑`/`↓` adjusts %, `a`/`d` adds/deletes breakpoint, `s` saves + hot-reloads immediately, `Esc` discards.
- **UX-7 Actionable, Non-Destructive Process Panel:**
  - Diff/update rows in place in `ProcessPanel` ([widgets.py:60-87](../gpuctl/widgets.py#L60-L87)) so the user's selected row and scroll offset are **never reset** on refresh.
  - Support sorting (`S` cycles VRAM / GPU% / CPU% / PID), parent-child process tree toggle (`llama-swap → strata`), per-engine fdinfo split (`gfx`/`compute`/`dma`/`vcn`), and safe process termination (`K` → double-confirm `SIGTERM`, `Ctrl+K` → `SIGKILL`) for stuck VRAM consumers.
- **UX-8 Hardware-Safe Guardrails & Clear Feedback:**
  - When a fan write is rejected (driver read-only, laptop EC, missing `amdgpu.ppfeaturemask` overdrive bit), show an actionable one-line remediation hint instead of a generic error.
  - Display active throttle reasons (`THERMAL`, `POWER CAP`, `SW_THERMAL`) inline on the Power/Clock tile and status strip so users immediately know *why* clocks or `tok/s` dipped.

### 6.4 Terminal Compatibility & Accessibility
- **UX-9 Selectable Graph Render Modes (`braille` / `block` / `tty`):**
  - Support `block` (default smooth ridge), `braille` (higher vertical resolution, crisp thin lines), and `tty` (pure ASCII fallback for SSH/mobile terminals with broken Unicode box-drawing metrics).
- **UX-10 Theme Switching (`T`):**
  - Replace hardcoded RGB constants in `app.py` / `dashboard.py` with semantic theme palettes (`dark` default, `high-contrast`, `colorblind-safe` Okabe-Ito, `light`) cycled via `T` and persisted in config.

---

## 7. Configuration, Packaging & Repo Hygiene

- **CFG-1 Unified XDG Config & State:**
  - Consolidate `.gpuctl_state`, `.gpuctl_probe_interval`, `.gpuctl_layout`, and `.gpuctl_fancurve.json` from the repo root into:
    - Config: `~/.config/gpuctl/config.toml` (auto-migrating existing repo-root files on first run with a one-time notice).
    - State/Logs/History: `~/.local/state/gpuctl/` (matching the existing `requests/` session log directory).
- **CFG-2 Remove Hardcoded Personal Paths:**
  - Derive systemd user cgroup path dynamically via `os.getuid()` (`/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service/...`) or `/proc/<pid>/cgroup` lookup of the discovered inference server PID.
  - Make `RESTART_SCRIPT` and `strata-gate` integration purely opt-in via config/env, with zero hardcoded `~/Documents/AI/...` defaults.
- **CFG-3 Standard Packaging & Cleanup:**
  - Add `pyproject.toml` with `[project.scripts] gpuctl = "gpuctl.cli:main"` and `gpuctld = "gpuctl.daemon:main"` so `pipx install .` / `uv tool install .` work cleanly alongside `./run.sh`.
  - Remove the 11 untracked `*.bak-2026-12-*` files and add `*.bak*` to `.gitignore`.
  - Add hardware-free fixture suites (`tests/fixtures/` for RDNA2, RDNA3 `gpu_od`, Polaris, APU, and mocked NVML) plus a benchmark test enforcing the frame-render (<4 ms) and UI-thread non-blocking budgets.

---

## 8. Phased Delivery Roadmap

### Phase 0 — Immediate Bugfixes & Zero-Stall Perf Wins (1–2 days)
- [ ] Fix NVIDIA fan-curve emergency bug (`FanCurveController` primary-sensor awareness + `"edge"` default curves).
- [ ] Move `gatelock.engine_ram()`, `GateModal` HTTP/restart calls, and live `PcieLink` reads off the UI thread.
- [ ] Add O(log N)/reverse-walk deque slicing, cached DOM child handles, visibility-gated tile updates, `RequestTable` dirty-check + completed-row cache, and `ProcessPanel` in-place row updates (preserving cursor/scroll).
- [ ] Share fresh GPU samples with `_curve_tick()` and add HTTP keep-alive in `llama.py`.
- [ ] Clean up untracked `*.bak-*` files and dynamic cgroup UID discovery.
- **Exit criteria:** All existing tests pass + new regression tests for NVIDIA curve non-emergency, zero UI-thread blocking calls, and `RequestTable` idle zero-rebuild; frame render < 4 ms on 7,210-sample + 500-request synthetic benchmark.

### Phase 1 — Unified Backends, Direct NVML, Multi-GPU & PSI Stability (3–5 days)
- [ ] Introduce `gpuctl/backends/` (`GpuBackend` protocol, `amd_hwmon.py`, `nvidia_nvml.py`, `null.py` monitor-only fallback).
- [ ] Direct `ctypes` NVML telemetry + per-process stats (eliminating `nvidia-smi` forks).
- [ ] Multi-GPU discovery (VRAM-sorted dGPU default), `--gpu`, live `Tab` switcher, and AMD `power1_input` fallback + RDNA3/4 `gpu_od/fan_ctrl`.
- [ ] Memory pressure / freeze early-warning panel (`/proc/pressure/memory` PSI `some`/`full`, zram, cgroup `memory.current`/`memory.max`) + MoE offload strip.
- **Exit criteria:** Hardware-free fixture test matrix passes for RDNA2, RDNA3, Polaris, APU, NVIDIA, and multi-GPU; NVIDIA poll < 1 ms via NVML.

### Phase 2 — Interactive UX & Control Surface (3–5 days)
- [ ] Remove redundant `#control-bar`, add `?`/`F1` help & metric glossary, add `Space` freeze.
- [ ] Multi-metric main `ChartView` (Temps+Fan, Power+Clocks, VRAM+Busy, Inference tok/s) with dirty-frame caching, `_Palette` reuse, and X-axis event markers.
- [ ] In-TUI Visual Fan Curve Editor (`e`) with live `(temp, pct)` crosshair and breakpoint editing.
- [ ] Request Gantt timeline (`r` mode 3), selectable `RequestTable` + `Enter` detail modal, `/` filter, and Process Panel sort/tree/safe-kill.
- [ ] Safe hardware-bounded Power Caps (`power1_cap` / NVML) + `tok/s/W` & `J/1K tok` efficiency metrics + inference-aware pre-cooling hook.
- **Exit criteria:** Full keyboard-driven workflow verified via Textual pilot tests (freeze, chart switch, curve edit + save, request detail, process sort/preserve-cursor, help modal).

### Phase 3 — Daemon (`gpuctld`), XDG Config, Packaging & Persistence (3–5 days)
- [ ] Build `gpuctld` systemd service + Unix socket RPC + `udev` rule generator + one-shot CLI (`status --json`, `profile`, `fan`, `power-cap`).
- [ ] Migrate dotfiles to XDG `~/.config/gpuctl/config.toml` + `~/.local/state/gpuctl/`, add `pyproject.toml`.
- [ ] Add optional SQLite/JSONL history ring-buffer (instant `15m`/`1h` backfill on launch) + Prometheus `/metrics` + `braille`/`block`/`tty` glyph modes + `T` theme cycling + vLLM/Ollama providers.
- **Exit criteria:** Closing TUI keeps fan curve active via `gpuctld`; zero sudo prompts when daemon or udev rule is active; `pipx install .` works cleanly; `tools/render_screenshots.py` updated for v2 visuals.
