# gpuctl: layout ideas and GPU support plan

Written 2026-11-08. This file is a task list for a coding agent (omp).
Each task has an id, a goal, the source of the idea, and the files to change.
Do one task per change. Run `PYTHONPATH=. .venv/bin/python tests/test_app.py`
after each task. It must print "all checks passed".

Current state (read before you start):

- gpuctl is AMD only. `gpuctl/hwmon.py` `HwmonSource.discover()` takes the
  FIRST `/sys/class/drm/card*/device/hwmon/hwmon*` with name `amdgpu`.
  If there is none, `app.py:997` runs `HwmonMissingApp` and the tool stops.
- One data record per tick: `hwmon.py` `Sample` (temps edge/junction/mem,
  fan rpm, pwm, pwm_enable, gpu/mem busy, power, VRAM, GTT, sclk, mclk).
- Power comes only from `power1_average` (`hwmon.py:295`).
- Fan control writes `pwm1` and `pwm1_enable` through sudo
  (`privileged.py` `sudo_write`, `RootFanHelper`). The curve logic is
  `fancurve.py`.
- Per-process VRAM and engine time: `gpu_processes.py` reads
  `/proc/<pid>/fdinfo` and keeps only `drm-driver: amdgpu`.
- Layouts: `app.py:75` `LAYOUTS = (("focus","1 Focus"),("classic","2 Classic"))`,
  cycled with `t`. Widgets in `dashboard.py`, `widgets.py`, `graphs.py`,
  styles in `styles.tcss`.
- Model server panel: `llama.py` (request records, phases), `dashboard.py`
  `RequestTable` (`r` toggles the phase view).

---

## Part A. Layout and view ideas

### A.1 Sources studied

| Tool | What to take from it | Reference |
|---|---|---|
| Strata `strata monitor` (TUI) | 6 views on keys 1-6, freeze, filter, row detail, help pane | `~/Documents/AI/Strata/strata_cli/render.py` (`VIEWS`), `monitor.py` (bindings), `dashboard.py`, `detail_dashboard.py` |
| Strata app monitor (web) | "Now" vs "Last request" rates, disk read MB/s, compact GPU table, recent requests table | `~/Documents/AI/Strata-app/apps/host/src/components/NativeMonitor.tsx` |
| btop 1.4.x | box presets, toggle boxes by digit, graph symbols, per-box graph style, mirrored GPU graph | https://github.com/aristocratos/btop (README "Configurability", `btop.conf` keys `presets`, `shown_boxes`, `graph_symbol*`, `gpu_mirror_graph`, `show_gpu_info`) |
| nvitop | process tree, per-process GPU SM and memory, env view, filters, threshold colors | https://github.com/XuehaiPan/nvitop , https://linuxcommandlibrary.com/man/nvitop |
| nvtop | multi-vendor (NVIDIA, AMD, Intel), one chart per GPU, process list | https://github.com/Syllo/nvtop , https://techearl.com/nvtop-gpu-monitoring-linux |
| amdgpu_top | SMI-style compact view, `gpu_metrics`, fdinfo engines, sensors, JSON dump mode | https://github.com/Umio-Yasuno/amdgpu_top , https://docs.rs/amdgpu_top |
| all-smi | alert thresholds, many hosts and accelerators in one screen | https://www.linuxlinks.com/all-smi-monitor-gpu-npu/ , https://github.com/inureyes/all-smi |
| amdtop | btop/nvitop look for AMD CPU + GPU + NPU | https://terminaltrove.com/amdtop/ , https://community.frame.work/t/amdtop-a-btop-nvitop-inspired-linux-tui-system-monitor-cpu-gpu-npu/83600 |
| nviwatch | small Rust NVIDIA TUI, process kill, GPU picker | https://lib.rs/crates/nviwatch |
| LACT | GUI for AMD and NVIDIA: fan curves, power cap, clocks | https://github.com/ilya-zlobintsev/LACT |

### A.2 Strata monitor: what each view shows

Use this as the model for gpuctl views. Keys in Strata: `1`-`6` view,
`left`/`right` step view, `space` freeze, `r` refresh, `tab`/`shift+tab`
step panes, `t` theme, `/` filter, `enter` row detail, `?` or `F1` help.

| View | Panels |
|---|---|
| 1 Overview | THROUGHPUT (big PROMPT tok/s and ANSWER tok/s, each with a sparkline), GPUS (VRAM meter per GPU and its stage), CONTEXT / BATCHING (contexts held of capacity), PARALLEL SLOTS, REQUESTS (ID STATE ROUTE PROMPT OUT SLOT t/s 1ST ENGINE) |
| 2 Serving | REQUEST PRESSURE, BATCHING / ADMISSION, REQUEST FLOW, QUEUE / SLOT PHASES, ENGINE SLOTS / CONTEXT, GPU FLEET / FOCUS |
| 3 Requests | CONCURRENCY, LATENCY / CONTEXT, IN FLIGHT, RECENTLY FINISHED, SELECTED REQUEST |
| 4 Engine | TOPOLOGY, PERFORMANCE, STAGES / HOST SPAN, BATCH WINDOW, SLOT CONTEXTS, READING THE NUMBERS (help text) |
| 5 Hardware | GPU FLEET, HOST MEMORY, GPU CARDS, SENSOR HISTORY, SELECTED DEVICE |
| 6 Logs | REQUEST ACTIVITY, CONTINUITY / SOURCE, RECENT EVENT TIMELINE, REQUEST LIFECYCLES, WHAT THIS VIEW CONTAINS |

### A.3 btop options worth copying

- `presets`: string of up to 9 presets, each `box:position:graph,...`
  (example: `"cpu:1:default,proc:0:default cpu:0:block,net:0:tty"`).
  Preset 0 shows every box. Keys `p` / `P` cycle presets.
- `shown_boxes`: digits toggle boxes (`1` cpu, `2` mem, `3` net, `4` proc,
  `5`+ gpu0..gpu5).
- `graph_symbol` = `braille`, `block` or `tty`, plus a per-box override
  (`graph_symbol_cpu`, `graph_symbol_gpu`, ...). `tty` works on any terminal.
- `gpu_mirror_graph`: GPU graph drawn up and down from a center line.
- `show_gpu_info`: GPU line inside the CPU box when the GPU box is hidden.
- `proc_left`, `cpu_bottom`, `mem_below_net`: move boxes, no code per layout.
- `nvml_measure_pcie_speeds`, `rsmi_measure_pcie_speeds`: PCIe RX/TX rates.

### A.4 Tasks: layouts and views

Priority: P1 = do first, P3 = nice to have.

**L01 (P1) Layout presets from config.**
Replace the fixed `LAYOUTS` tuple (`app.py:75`) with presets read from
`~/.config/gpuctl/config.toml`, in btop form: `"gpu:0:braille,llm:1:default"`.
Keep "focus" and "classic" as built-in presets 1 and 2. `t` cycles, digits
`1`-`9` jump. Source: btop `presets`.

**L02 (P1) Toggle panels by key.**
Each panel (GPU graphs, fan curve, processes, host, requests) gets one key
that shows or hides it, like btop `shown_boxes`. Store the set in config.

**L03 (P1) Freeze.**
`space` stops screen updates (sampling continues into history). Header shows
"FROZEN". Source: Strata monitor.

**L04 (P1) Help pane.**
`?` / `F1` opens a pane that explains every number on screen, like Strata's
"READING THE NUMBERS": RD/S = new prompt tokens / engine read time; TOK/S =
output tokens / engine decode time; GAP = idle time between two requests.

**L05 (P1) Inference overview view.**
Big two numbers at the top: READ tok/s and GEN tok/s of the current or last
request, each with a sparkline of the last N requests. Then "Now" vs "Last
request" (Strata app `NativeMonitor.tsx`). Data: `llama.py` `read_rate()`,
`decode_tok_s`.

**L06 (P1) Request timeline (Gantt).**
One row per request on a time axis: read bar, gen bar, gap, swap marker.
Colors: read dark_turquoise, gen pale_green3, compaction orchid (same as the
`RequestTable` colors). Makes "the GPU sat idle during tool calls" visible.
Source: Strata "REQUEST LIFECYCLES", "QUEUE / SLOT PHASES".

**L07 (P1) Memory pressure panel (freeze early warning).**
Show MemFree, page cache, anon, zram used, memory PSI `some` and `full`
(`/proc/pressure/memory`), and the llama-swap cgroup `memory.current` against
`memory.max` with `anon` / `file` from `memory.stat`. Turn red when PSI full
stays above 20% for 10 s. Do NOT show MemAvailable as "free": it counts the
expert page cache. Reason: every freeze in stack/CLAUDE.md (2026-10-31) had
PSI full above 20% for minutes first.

**L08 (P2) Expert cache / offload panel.**
For MoE engines that stream weights: cache hit rate, PCIe share, RAM blobs vs
file blobs, NVMe read MB/s and MB per token. Strata request fields
`hit_rate`, `pcie_share`, `ram_blobs`, `file_blobs`, `file_mb`. Disk rate
from `/proc/diskstats` of the model drive. Source: Strata app "Disk read MB/s".

**L09 (P2) Selected request detail.**
`enter` on a row in `RequestTable` opens a modal with every field of the
record (prompt, reused, read, read_s, decode_s, first token, hit rate, model,
kind, session). Source: Strata "SELECTED REQUEST".

**L10 (P2) Row filter.**
`/` filters requests and processes by text (model, kind, process name).
Source: Strata monitor, nvitop.

**L11 (P2) Graph symbol setting.**
`braille`, `block`, `tty` for `graphs.py`, one global value plus per-panel
override. `tty` mode for SSH from a Mac terminal with poor fonts.

**L12 (P2) Mirrored GPU graph.**
Busy % above a center line, VRAM % or power below. Source: btop
`gpu_mirror_graph`.

**L13 (P2) Compact SMI view.**
One line per GPU, nvidia-smi style: name, temp, fan, power/cap, VRAM, busy,
clocks, PCIe gen x width. Good for 80x24 and for many GPUs. Source:
amdgpu_top SMI mode, nvtop header.

**L14 (P2) Process tree and engine split.**
Group GPU processes under their parent (llama-swap -> strata, docker ->
llama-server). Show per-engine time (gfx, compute, dma, dec, enc) from
fdinfo `drm-engine-*`. Source: nvitop tree, amdgpu_top fdinfo.

**L15 (P2) Efficiency numbers.**
tok/s per watt and joules per 1K output tokens per request
(power samples during decode_s). Useful to pick a power cap.

**L16 (P2) Throttle and limit flags.**
Show why clocks drop: thermal, power cap, current. AMD: `throttle_status`
in `gpu_metrics` (task G-AMD-04). NVIDIA: `nvmlDeviceGetCurrentClocksEventReasons`.

**L17 (P3) Alerts.**
Thresholds in config (junction temp, VRAM %, PSI full, decode tok/s below X)
make the panel border red and can run a command. Source: all-smi.

**L18 (P3) JSON / log export.**
`gpuctl --json` prints one Sample plus request summary per line, like
`amdgpu_top --json`. Lets scripts and freeze-log reuse the readers.

**L19 (P3) Training view.**
For fine-tune runs: tail a JSONL/CSV log (path in config) and plot loss,
step time, samples/s, learning rate; next to GPU memory headroom and temps.
Mark a step time spike when power or clocks drop at the same time.

**L20 (P3) Theme cycle.**
`T` cycles 2-3 themes in `styles.tcss` (dark, light, high contrast).
Source: Strata monitor `t`.

**L21 (P3) Multi-host.**
Read a second box over HTTP (the `--json` stream from L18). Source: all-smi.

---

## Part B. Vendor layer (needed by Part C and Part D)

**G-CORE-01 (P1) GPU backend interface.**
Add `gpuctl/backends/base.py` with a `GpuBackend` protocol:
`discover() -> list[GpuDevice]`, `read_sample() -> Sample`,
`limits() -> GpuLimits`, `link() -> PcieLink`, `processes()`,
and `capabilities` with flags: `fan_mode` (`pwm` | `od_curve` | `nvml` |
`none`), `power_cap_write`, `junction_temp`, `mem_temp`, `gtt`, `per_process`.
Move today's code to `backends/amd_hwmon.py` with no behavior change.
The UI hides controls the backend cannot do instead of failing.

**G-CORE-02 (P1) Device picker.**
`--card <index|pci slot>` and a key to switch. Default: the device with the
most VRAM, not the first card. Today an APU + dGPU box can pick the iGPU.

**G-CORE-03 (P1) Monitor-only mode.**
When no supported GPU is found, start anyway with host, memory and request
panels and a one-line notice. Replace the hard stop in `app.py:997`
(`HwmonMissingApp`).

**G-CORE-04 (P1) Root helper commands per backend.**
`privileged.py` writes sysfs with `sudo tee`. Add a command set that the
root helper understands: `set_fan(pct)`, `set_auto()`, `set_curve(points)`,
`set_power_cap(w)`. AMD maps them to sysfs, NVIDIA to NVML calls in a root
Python helper. Always restore auto fan mode on exit and on crash
(`atexit` plus signal handlers).

**G-CORE-05 (P2) Test fixtures.**
Fake sysfs trees in `tests/fixtures/` for: RDNA2 (this box), RDNA3 with
`gpu_od/fan_ctrl`, Polaris (edge temp only), APU (small VRAM, big GTT, no
fan). Fake NVML module for NVIDIA. Every backend test runs without hardware.

---

## Part C. NVIDIA GPUs with 8 GB or more

### C.1 Cards in scope (common for local AI)

- Pascal: GTX 1070 / 1070 Ti / 1080 (8 GB), 1080 Ti (11 GB). Check driver
  support: recent NVIDIA driver branches drop old generations; verify
  before you promise support.
- Turing: RTX 2060 12 GB, 2070 / 2080 (8 GB), 2080 Ti (11 GB), Titan RTX (24 GB).
- Ampere: RTX 3060 (12 GB, also 8 GB), 3060 Ti / 3070 / 3070 Ti (8 GB),
  3080 (10 / 12 GB), 3080 Ti (12 GB), 3090 / 3090 Ti (24 GB), RTX A4000 (16 GB),
  A5000 (24 GB).
- Ada: RTX 4060 (8 GB), 4060 Ti (8 / 16 GB), 4070 family (12 GB), 4070 Ti
  Super / 4080 (16 GB), 4090 (24 GB).
- Blackwell: RTX 5060 (8 GB), 5060 Ti (8 / 16 GB), 5070 (12 GB),
  5070 Ti / 5080 (16 GB), 5090 (32 GB).
- Laptop GPUs: monitor only. Fan control is usually owned by the EC.

### C.2 Tasks

**G-NV-01 (P1) NVML reader.**
New `backends/nvidia_nvml.py`, optional dependency `nvidia-ml-py`
(import name `pynvml`). If the import fails or `nvmlInit` fails, the backend
reports "not available" and discovery moves on. Map to `Sample`:
- `gpu_busy_pct`, `mem_busy_pct`: `nvmlDeviceGetUtilizationRates`.
- `vram_used`, `vram_total`: `nvmlDeviceGetMemoryInfo` (use `_v2` when present:
  it reports reserved memory apart).
- `edge_c`: `nvmlDeviceGetTemperature(NVML_TEMPERATURE_GPU)`. GeForce cards
  usually give no junction or memory temp: set those to None
  (capability flags off).
- `power_w`: `nvmlDeviceGetPowerUsage` (mW). Cap: `nvmlDeviceGetEnforcedPowerLimit`,
  range: `nvmlDeviceGetPowerManagementLimitConstraints`.
- `sclk_mhz`, `mclk_mhz`: `nvmlDeviceGetClockInfo(NVML_CLOCK_GRAPHICS / NVML_CLOCK_MEM)`.
- Fans: `nvmlDeviceGetNumFans`, `nvmlDeviceGetFanSpeed_v2` (percent, per fan),
  `nvmlDeviceGetMinMaxFanSpeed`. NVML gives percent, not RPM: show percent
  and hide the RPM field. Some cards report no fan: set `fan_mode` = `none`.
- PCIe: `nvmlDeviceGetCurrPcieLinkGeneration/Width`,
  `nvmlDeviceGetMaxPcieLinkGeneration/Width`, `nvmlDeviceGetPcieThroughput`
  (RX/TX KB/s).
- Throttle: `nvmlDeviceGetCurrentClocksEventReasons` (older name
  `...ClocksThrottleReasons`) for task L16.
- No GTT on NVIDIA: hide the GTT bar.

**G-NV-02 (P1) NVIDIA per-process memory.**
`gpu_processes.py` keeps only `drm-driver: amdgpu`. For NVIDIA use
`nvmlDeviceGetComputeRunningProcesses` and
`nvmlDeviceGetGraphicsRunningProcesses` (pid, used memory) and
`nvmlDeviceGetProcessUtilization` (SM %, per pid). Do not depend on fdinfo
for the proprietary driver.

**G-NV-03 (P1) NVIDIA fan control.**
`nvmlDeviceSetFanSpeed_v2(handle, fan_index, percent)` per fan, and
`nvmlDeviceSetDefaultFanSpeed_v2` to give control back to the driver.
Needs root, so it runs in the root helper (G-CORE-04). It works without X or
Wayland. The setting does not survive a driver reload: gpuctl must keep its
curve loop running and restore default on exit. Clamp to
`nvmlDeviceGetMinMaxFanSpeed`. The old `nvidia-settings GPUTargetFanSpeed`
route needs an X server: do not use it.
References: https://docs.nvidia.com/deploy/nvml-api/group__nvmlDeviceCommands.html ,
https://forums.developer.nvidia.com/t/how-to-control-fan-speed-on-ubuntu-23-04-server-without-screen/267647

**G-NV-04 (P2) NVIDIA power cap.**
`nvmlDeviceSetPowerManagementLimit(handle, mW)` in the root helper, inside
the constraint range. Same effect as `nvidia-smi -pl <W>`. Not persistent:
offer a "reapply at start" option. Power cap is the main tool for tok/s per
watt on 3090/4090 boxes (task L15).

**G-NV-05 (P2) Persistence and clocks info.**
Show persistence mode (`nvmlDeviceGetPersistenceMode`). Without it, NVML
calls on an idle headless GPU can be slow. Show locked clocks if set. Do not
write clocks in v1.

**G-NV-06 (P2) Engine panel on NVIDIA.**
`llama.py` is engine-agnostic. Hide AMD-only hints (HIP env flags, rocBLAS
tuning file, RDNA2 notes) when the backend is NVIDIA. Strata, llama.cpp and
vLLM all run on CUDA.

**G-NV-07 (P3) Multi-GPU NVIDIA.**
Order devices by NVML index and by PCI bus id (they can differ from
`CUDA_VISIBLE_DEVICES` order; show both). Split-model servers (llama.cpp
`--tensor-split`) need all GPUs in the SMI view (L13).

Reference for an existing Linux NVML fan and power tool: LACT 0.6.0 NVIDIA
support (Maxwell and newer, works on Wayland):
https://gamingonlinux.com/2024/11/linux-gpu-configuration-tool-lact-adds-nvidia-support

---

## Part D. Other AMD GPUs with 8 GB or more

### D.1 Cards in scope

- Polaris: RX 470 / 480 / 570 / 580 / 590 (8 GB).
- Vega: Vega 56 / 64 (8 GB HBM2), Radeon VII (16 GB).
- RDNA1: RX 5700 / 5700 XT (8 GB).
- RDNA2: RX 6600 / 6600 XT / 6650 XT (8 GB), 6700 XT / 6750 XT (12 GB),
  6800 / 6800 XT / 6900 XT / 6950 XT (16 GB). This box is an RX 6800.
- RDNA3: RX 7600 (8 GB), 7600 XT (16 GB), 7700 XT (12 GB), 7800 XT / 7900 GRE
  (16 GB), 7900 XT (20 GB), 7900 XTX (24 GB).
- RDNA4: RX 9060 XT (8 / 16 GB), RX 9070 / 9070 XT (16 GB).
- APUs with shared memory: Strix Halo (Ryzen AI Max, up to 128 GB unified),
  Phoenix / Hawk Point / Strix Point (780M / 890M). VRAM is a small carve-out;
  the real pool is GTT.

### D.2 Tasks

**G-AMD-01 (P1) RDNA3 / RDNA4 fan curve (gpu_od).**
On these cards `pwm1_enable = 1` (manual) is often refused or ignored. The
kernel offers instead `device/gpu_od/fan_ctrl/`:
- `fan_curve`: read gives the points and the allowed temp / PWM range.
  Write `"<index> <temp_c> <pwm_pct>"` per point, then `"c"` to commit,
  `"r"` to reset to the default.
- `fan_minimum_pwm`, `fan_target_temperature`,
  `acoustic_limit_rpm_threshold`, `acoustic_target_rpm_threshold`:
  same write, then `"c"`.
- Zero RPM files (`fan_zero_rpm_enable`, `fan_zero_rpm_stop_temperature`)
  exist on newer kernels only: use them if present.
- A write to any of these files puts the fan in manual mode. Do not set
  `pwm1` and these files at the same time.
- They need the overdrive bit in `amdgpu.ppfeaturemask` (0x4000). If the
  folder is missing, show "fan control needs amdgpu.ppfeaturemask with
  overdrive" and run monitor-only for the fan.
Map gpuctl's curve (`fancurve.py`) to the card's point count; the card
runs the curve itself, so gpuctl does not need a loop for this mode
(`fan_mode = od_curve`).
Reference: https://docs.kernel.org/gpu/amdgpu/thermal.html

**G-AMD-02 (P1) Power source fallback.**
`hwmon.py:295` reads only `power1_average`. Many RDNA3+ cards and newer
kernels give `power1_input` instead (or both). Read `power1_average`, then
`power1_input`. APUs may give neither: show "n/a".

**G-AMD-03 (P1) Card choice on APU + dGPU boxes.**
See G-CORE-02. Also: in `gpu_processes.py`, keep the `drm-pdev` match so the
iGPU's processes do not mix with the dGPU's.

**G-AMD-04 (P2) gpu_metrics reader.**
Parse `device/gpu_metrics` (binary). Header: `structure_size` (u16),
`format_revision` (u8), `content_revision` (u8). dGPUs use v1.x, APUs v2.x
and v3.x. Fields of use: `temperature_hotspot`, `temperature_mem`,
`average_socket_power` / `current_socket_power`, `current_gfxclk`,
`current_fan_speed`, `throttle_status` / `indep_throttle_status`, per-core
APU data. Layouts: kernel `drivers/gpu/drm/amd/include/kgd_pp_interface.h`
(`struct gpu_metrics_v1_*`, `v2_*`, `v3_*`). amdgpu_top parses all
versions: use it as the reference. Unknown revision: skip, no crash.

**G-AMD-05 (P2) Missing sensors on old cards.**
Polaris and some Vega give only `edge` temp, no junction / mem labels, and
some give no `mem_busy_percent`. All `Sample` fields are already optional:
check each widget hides the bar instead of showing 0.
RDNA1 / Polaris pwm1 manual mode works like RDNA2: keep today's path.

**G-AMD-06 (P2) APU memory view.**
When VRAM total is under 2 GB and GTT is large, show GTT as the main memory
bar and VRAM as "carve-out". No fan, no pwm: `fan_mode = none`.
Also show the TTM limit (`/sys/module/ttm/parameters/pages_limit`) because it
caps model size on Strix Halo.

**G-AMD-07 (P2) Power cap write.**
`power1_cap` (microwatts) inside `power1_cap_min` / `power1_cap_max`.
gpuctl already reads them (`hwmon.py:251-253`). Add a modal to set it
through `sudo_write`, and a "reset to default" (`power1_cap_default` when
present).

**G-AMD-08 (P3) Clock and DPM info.**
Show `pp_dpm_sclk`, `pp_dpm_mclk`, `pp_dpm_fclk`, `pp_dpm_socclk`,
`pp_dpm_pcie` (the line with `*` is active) and
`power_dpm_force_performance_level`. Read only in v1. `pp_od_clk_voltage`
has a different format per generation (Polaris / Vega state tables, RDNA
min / max, RDNA3+ offsets): do not write it in v1.

**G-AMD-09 (P2) ROCm target and override hint.**
Read `gfx_target_version` from `/sys/class/kfd/kfd/topology/nodes/*/properties`
and show the gfx name (gfx1030, gfx1031, gfx1100, gfx1201, ...). ROCm
supports only some targets. Cards like the 6700 XT (gfx1031) or 6600
(gfx1032) usually run with `HSA_OVERRIDE_GFX_VERSION=10.3.0`; show that
hint when the target is not in a known-supported list. Vulkan backends
(llama.cpp Vulkan) work on all of them: mention it in the hint.

**G-AMD-10 (P3) Strata AMD hints per gfx.**
The box env flags (`STRATA_RDNA2_SGEMM=1`, `STRATA_HIP_PROMPT_F16=1`) and
the rocBLAS tuning table are valid for gfx1030 and this rocBLAS build only.
If gpuctl shows engine hints, key them by gfx target and say "retune after a
ROCm upgrade" (`build-hip/tune_rocblas`).

**G-AMD-11 (P3) fdinfo engine names.**
Engine names in `drm-engine-*` change by generation (`gfx`, `compute`,
`dma`, `dec`, `enc`, `enc_1`, `jpeg`, `vcn_unified` ...). Show any name the
kernel gives, do not keep a fixed list.

### D.3 Out of scope for now

Intel Arc (A770 16 GB, A750 8 GB, B580 12 GB): `xe` / `i915` hwmon and fdinfo
give temp, power and per-process memory; fan control is not offered by the
kernel. Possible later as a monitor-only backend.

---

## Suggested order

1. G-CORE-01, G-CORE-03, G-AMD-02 (no new features, removes hard stops).
2. G-CORE-02, G-AMD-03, G-CORE-05.
3. L03, L04, L05, L07 (inference value on this box now).
4. G-NV-01, G-NV-02, G-NV-03, G-CORE-04.
5. G-AMD-01, G-AMD-06, G-AMD-09.
6. L01, L02, L06, L08, L13, then the rest.

## Sources

- https://github.com/aristocratos/btop
- https://github.com/XuehaiPan/nvitop
- https://linuxcommandlibrary.com/man/nvitop
- https://github.com/Syllo/nvtop
- https://techearl.com/nvtop-gpu-monitoring-linux
- https://github.com/Umio-Yasuno/amdgpu_top
- https://docs.rs/amdgpu_top
- https://www.linuxlinks.com/all-smi-monitor-gpu-npu/
- https://terminaltrove.com/amdtop/
- https://community.frame.work/t/amdtop-a-btop-nvitop-inspired-linux-tui-system-monitor-cpu-gpu-npu/83600
- https://lib.rs/crates/nviwatch
- https://github.com/ilya-zlobintsev/LACT
- https://gamingonlinux.com/2024/11/linux-gpu-configuration-tool-lact-adds-nvidia-support
- https://docs.kernel.org/gpu/amdgpu/thermal.html
- https://docs.nvidia.com/deploy/nvml-api/group__nvmlDeviceCommands.html
- https://forums.developer.nvidia.com/t/how-to-control-fan-speed-on-ubuntu-23-04-server-without-screen/267647
- Local: `~/Documents/AI/Strata/strata_cli/` (render.py, monitor.py,
  dashboard.py, detail_dashboard.py),
  `~/Documents/AI/Strata-app/apps/host/src/components/NativeMonitor.tsx`
