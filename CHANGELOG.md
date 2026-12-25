# Changelog

Notable changes to GPU Control Panel. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the version
numbers follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Multi-vendor and multi-GPU telemetry**: AMD hwmon/binary metrics and
  NVIDIA NVML backends, GPU discovery/selection, and a Compact preset with
  one SMI-style line per GPU.
- **Thermal preset**: a live fan-curve preview with hysteresis, emergency,
  live-temperature and fan-speed markers.
- **Optional services**: a Unix-socket daemon/RPC client, CLI entry points,
  SQLite history, Prometheus export, udev/systemd packaging, and vLLM,
  Ollama, llama.cpp and Strata inference adapters. The standalone `./run.sh`
  remains available without a daemon.
- **Safer process termination**: lowercase `k` retains single-confirm
  `SIGTERM`, uppercase `K` requires two confirmations, and `Ctrl+K` confirms
  `SIGKILL`; PID and command verification remains mandatory.

### Changed

- Configuration and state use XDG directories, with non-destructive legacy
  migration. GPU, host and inference polling stays off the Textual event
  loop, and persistence/metrics export failures do not stop monitoring.
- Fan-curve and power-cap changes are transactional when a daemon or native
  controller is used; failed hardware changes attempt rollback.

### Fixed

- Process-table updates use stable row/column keys and preserve the cursor.
- Compact polling skips unavailable cards without hiding the other GPUs, and
  frozen updates do not repaint hidden or frozen tiles.

## [1.3.0] - 2026-12-22

### Added

- **NVIDIA GPU support**: `nvidia-smi`-backed readings when no amdgpu
  hwmon exists, PCIe link display for eGPU slots, and process
  attribution via `nvidia-smi`.
- **NVIDIA fan control**: NVML-backed fan curve, profile, manual %
  and firmware auto via a root helper.
- `strata-nemochonk` detection as a Strata engine.

### Changed

- Polling is smoother: GPU and host samples run in worker threads, and
  GPU, host and inference results coalesce into a single dashboard
  repaint per tick.
- The sudo password is lazy: no prompt on launch (even with an
  autostart fan-curve config). The first explicit fan change prompts
  once, and the cached password/helper is reused for later changes.

## [1.2.1] - 2026-12-06

### Added

- The classic SPEED tile (layout 2) shows the context in use, its size and a
  fill bar (`ctx 27.2K/128K 21% ████░░`), for Strata and llama.cpp.

## [1.2.0] - 2026-12-05

### Added

- **Gate lock** (`g`): see who asked strata-gate for each model swap or
  load, block model changes (lock to the loaded model or to one model), and
  unload the model.
- **Request clients**: the process panel (`v`) lists strata-gate requests
  with the client that sent each one.
- **Request phases** (`r`): Recent requests can show one line per phase
  (read, gen, gap) with its tokens, time and speed.
- The READ column uses the engine's own read-token count when it has one.

### Changed

- Reload the fan curve config is now `R` (was `r`).

### Fixed

- No false swap rows when the same llama.cpp model is selected again.
- Prompt read progress on servers that grow the prompt count while they read
  it, or count the pending draft while they decode.
- Short answers that end between two polls still get a TOK/S estimate.

## [1.1.42] - 2026-11-01

### Added

- Optional compaction marks: when strata-gate runs, Recent requests labels
  an opencode summary request as `compact`, so its time stands apart from
  the next request. gpuctl reads `GPUCTL_GATE_URL` (default
  `http://127.0.0.1:8082/gate/status`); set it to `off` without a gate.
- **READ column**: how long each request spent reading its prompt, apart
  from the total. A long cache re-read (such as a compaction after a Strata
  reload) is now visible on its own.

### Changed

- `run.sh` follows symlinks, so `ln -s $PWD/run.sh ~/.local/bin/gpuctl`
  gives a `gpuctl` command that works from any folder.
- The big numbers in the Focus cards use the bold heavy-line digit font.
- The speed range bar: a cat chasing a ball of wool marks the current tok/s
  instead of a dot; the track behind it carries the green-to-orange colour.
- Recent requests speak plainly: STARTED, STATUS, CACHED, OUTPUT and TOTAL
  replace TIME, STATE, REUSE, OUT and DUR. Statuses read active, done, limit,
  cancel and failed (Strata's "stop" is a normal end, so it shows as done).
  Durations read 12.3s, 8m39s or 52m. The session log uses the same words.

### Fixed

- A poll timer firing during shutdown could crash on the missing chart.
- Recent requests: the TOK/S column shows the mean decode rate of each run
  (tokens over generate time), not the last smoothed reading. A running
  Strata row uses Strata's own mean.
- Graph bars no longer change value after they are drawn while the history
  is shorter than the timeframe. The span grew on every tick, which
  re-averaged every bar; it now grows in steps (15s, 30s, 1m, 2m, ...).

## [1.1.0] - 2026-11-01

### Added

- **Layouts, switched with `t`.** Layout 1 "Focus" is the new default; layout
  2 "Classic" is the 1.0 dashboard. The choice is saved across restarts.
  Layouts are a list in `app.py` plus their rules in `styles.tcss`, so new
  ones are easy to add.
- **Focus layout: three big cards on top.** SPEED shows decode tok/s in large
  digits with a sparkline, and a `min ├──●──┤ max` bar that shows where the
  current speed sits in this session's range (the dot is green near max,
  orange near min). CONTEXT shows the fill in large digits with a full-width
  bar (green, yellow from 75%, red from 90%) and the free tokens. PROMPT shows
  reading progress live (percent, tokens read, rate, time left), or the last
  prompt's size and read rate when idle.
- **FAN tile** (Focus layout): RPM, pwm percent, sparkline and min/max.
- **Request history since launch.** Recent requests keep every request of the
  session, survive model swaps with a divider row naming the new model, and
  scroll back to the first entry.
- **Session logs** in `~/.local/state/gpuctl/requests/`, saved every 30 s and
  on quit, and an "Open log" button that copies the folder path.
- **Phone layout.** Below 110 columns everything stacks into one scrolling
  column; below 70 columns the chart gets shorter. The request table drops
  columns as the width shrinks, so each request stays on one line.

### Changed

- **The probe rate drives all data**: GPU sensors, CPU, RAM, disk and the
  inference counters. Before, only the GPU sensors followed it. The fan curve
  keeps its own 1 s timer so the fan always reacts quickly.
- The sidebar is wider, so request rows fit beside the scrollbar.

### Fixed

- **Per-process GPU numbers.** A process with several fds onto one DRM client
  had its VRAM counted once per fd; each client now counts once. GPU % now
  uses the busiest engine instead of the sum of all engines, which reached
  the 100% cap too early.

## [1.0.0] - 2026-10-25

First tagged release. The dashboard is new; fan control, the temperature
graph, the process table and the keys that reach them work as they did on the
development line, with no state files to migrate.

### Added

- **Eight dashboard tiles**, two rows of four: speed, GPU temperature, VRAM,
  power, GPU load, PCIe, CPU and disk. Each tile has one shape: the current
  value, a context line, a two-minute sparkline three rows tall, and the
  session's min/max underneath. The tile scale comes from its own ceiling
  (VRAM against total, power against the cap, load against 100%) or from the
  window's maximum when the quantity has no ceiling.
- **Split speed readout.** Decode tokens per second is the tile's value and
  the prefill rate sits on the context line, marked `reading` while a prompt
  is being processed. The two rates are no longer averaged into one number.
- **The three GPU temperatures in one tile**, edge, junction and memory on
  the value line, each coloured by its distance to its own critical limit,
  with the three limits on the context line and a min/max that covers all
  three sensors.
- **PCIe link reporting.** Generation, width and the one-way bandwidth of the
  negotiated link (`32.0 GB/s` for Gen4 x16), with `idle link` when the
  kernel reports the link powered down or narrowed. `PcieLink` also carries
  the link's maximum, so a power-managed idle link can be told apart from a
  genuinely narrowed one.
- **Memory-controller load** (`mem_busy_percent`) sampled from hwmon, and the
  graph the PCIe tile draws, because `amdgpu` exposes no PCIe traffic
  counter.
- **Host sampling** from `/proc/stat` (CPU jiffies), `/proc/meminfo` (RAM and
  swap) and `/proc/diskstats` (sector counters, whole disks only, resolved
  through `/sys/block`), once a second. Paths are injectable so the parsers
  are tested against fixtures.
- **System meters.** Context fill, system RAM, swap and fan duty as one-line
  bars, with the fan's mode, duty, curve target and `HOT` state on the `MODE`
  line, and the three curve profile buttons under them.
- **Recent requests table.** Newest first, using every row the panel has
  (eleven at 172x48): time, state, prompt tokens, tokens reused from the
  cache, output tokens, tokens per second and duration. Strata serves its own
  list under `/metrics`; for llama.cpp, which keeps no history, the monitor
  records each request as it starts, polls and finishes.
- **Status strip** across the top: inference state, model name, context use,
  request count, server kind, and host CPU and RAM at a glance.
- **Multi-series sparklines** (`render_sparkline_series`) with an explicit y
  range, replacing the single hardcoded 0-100 scale.
- Tests for the `/proc` parsers, the PCIe arithmetic, the request history
  mapping, the table's row count and the session min/max reset.

### Changed

- The main screen is a dashboard rather than a tile strip above three sidebar
  panels. The temperature graph and the process table keep their places; the
  process table now sits under the main area and is still toggled with `v`.
- `i` hides the whole tile grid instead of just the inference strip, and the
  binding is labelled `Tiles`.
- Sparklines are three rows tall and no longer leave blank rows inside a
  tile.
- The temperature tile draws only the junction curve. Three filled ridges on
  the same axis read as noise; the value line still carries all three
  readings and the min/max still covers them.
- The sidebar is 52 columns wide, sized for the request table.
- README reorganised around the dashboard, with a tile table, the `/proc` and
  `sysfs` sources, the module map and regenerated screenshots.

### Removed

- `gpuctl/inference.py`, the four-tile inference strip it drew.
- `TempPanel`, `FanPanel` and `PowerPanel`, and their `ProgressBar` rules in
  `styles.tcss`.

[Unreleased]: https://github.com/YamineRL/gpu-control-panel/compare/v1.3.0...HEAD
[1.2.1]: https://github.com/YamineRL/gpu-control-panel/compare/v1.2.0...v1.2.1
[1.2.0]: https://github.com/YamineRL/gpu-control-panel/compare/v1.1.42...v1.2.0
[1.1.42]: https://github.com/YamineRL/gpu-control-panel/compare/v1.1.0...v1.1.42
[1.1.0]: https://github.com/YamineRL/gpu-control-panel/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/YamineRL/gpu-control-panel/releases/tag/v1.0.0
