# PRD: `gpuctl` UI Redesign — "Obsidian & Signal"

- **Status:** Ready for Implementation
- **Target:** `gpuctl` v2.1 (builds on the current split-module working tree)
- **Date:** 2026-12-25
- **Scope:** Visual redesign of the default `focus` TUI, unified design tokens & themes, inline chart controls, 16-core vertical equalizer, glanceable request feed, plus two remaining real-hardware fixes (`nvidia_nvml.py` & `udev.py`).

---

## 1. Problem Statement & Design Goals

Even after the v2 feature and performance work, [assets/overview.png](../assets/overview.png) still looks visually busy because of four structural UI issues:

1. **Border soup:** 15+ separate bright-cyan rounded boxes plus 6 chunky gray default Textual buttons compete for equal visual weight and consume ~20% of terminal cells as chrome.
2. **Metric duplication:** `CPU`, `FAN`, `GPU TEMP`, and `CONTEXT` each appear in **two** different panels simultaneously.
3. **Cramped main stage:** The timeframe (`1m 5m 15m 1h`) and probe-rate (`- 2000ms +`) button bars occupy a dedicated 3-row floating band, squeezing the primary chart into the bottom ~30% of a `172×48` terminal.
4. **Flat visual hierarchy:** Every card uses the same `#38d6f5` border color, so neither keyboard focus nor thermal/PSI warnings stand out immediately.

### Goals
- **Calm chrome, loud signal:** Drop 15+ competing boxes down to **3 clear visual zones** separated by muted slate hairlines (`#2b3340`); reserve bright color strictly for live telemetry, keyboard focus, and alerts.
- **Zero metric duplication** in the default `focus` layout.
- **≥ 55–60% vertical height for the Main Stage** (chart + live request feed) at standard `172×48` and `140×40` terminal sizes.
- **Zero chunky default Textual buttons:** Replace gray button blocks with sleek inline border pills / segmented text tabs that remain both keyboard-driven and mouse-clickable.
- **Preserve backward compatibility:** Keep `classic` as the 8-tile layout preset (`t` cycles `focus → classic → compact → thermal`), and keep all existing keyboard shortcuts working.

---

## 2. Visual Language & Color System ("Obsidian & Signal")

### 2.1 Semantic Color Tokens

Define named palette tokens in `gpuctl/dashboard_common.py` (and matching CSS variables in `gpuctl/styles.tcss`) so themes swap cleanly without hardcoded RGB scattering:

| Token | `obsidian` (Default) | Purpose |
|---|---|---|
| `bg_canvas` | `#0d1117` | Main terminal canvas |
| `bg_surface` | `#131922` | Subtle hero-band & active-row elevation |
| `bg_pill` | `#1c2330` | Inactive inline pill / tab background |
| `bg_pill_active` | `#23354d` | Active tab / profile / timeframe pill |
| `border_muted` | `#2b3340` | Default hairline panel border & dividers |
| `border_focus` | `#58a6ff` | Currently focused widget border |
| `border_warn` | `#ff9a3c` | Amber alert (PSI 5–20%, temp approaching crit, throttle) |
| `border_crit` | `#ff4d5e` | Crimson alert (PSI > 20%, emergency fan, thermal crit) |
| `text_primary` | `#e6edf3` | Primary values & headings |
| `text_muted` | `#8b949e` | Secondary labels & units |
| `text_dim` | `#6e7681` | Hints, ticks, inactive tabs |
| `sig_speed` | `#3fb950` | Decode/prefill throughput, live status dot |
| `sig_edge` | `#38d6f5` | Edge temperature, cyan accents |
| `sig_junction` | `#ff9a3c` | Junction temperature, thermal warning |
| `sig_mem` | `#e070ff` | GPU memory temperature |
| `sig_memory` | `#58a6ff` | Context fill, VRAM, GTT |
| `sig_power` | `#e3b341` | Power draw, clocks, cap |
| `sig_fan` | `#39c5cf` | Fan speed / curve overlay |

### 2.2 Themes (`T`) & Layouts (`t`) — Orthogonal and Persisted Across Launches
- **Theme = visual skin (`T`):**
  - **`obsidian` MUST be a real registered Textual `Theme`** (registered via `self.register_theme(...)`, alongside custom registered `high-contrast` and `colorblind-safe` themes, plus Textual's built-in `textual-dark`, `nord`, `dracula`, and `textual-light`).
  - **No hardcoded dark-only CSS overrides:** `styles.tcss` must use Textual theme variables (`$background`, `$surface`, `$panel`, `$primary`, `$accent`, `$warning`, `$error`, `$text`, `$text-muted`) and `dashboard_common.py` must resolve chart/sparkline/signal colors from the active theme so every theme re-skins every layout cleanly.
  - Theme cycle order: `obsidian → textual-dark → nord → dracula → high-contrast → colorblind-safe → textual-light`.
- **Layout = structural arrangement (`t`):**
  - `focus` (new 4-zone zero-duplication layout), `classic` (8-tile grid), `compact` (multi-GPU SMI), `thermal` (live curve preview).
  - Any theme works with any layout (e.g., `focus` + `nord`, `classic` + `obsidian`, `compact` + `textual-light`).
- **Restore last selected theme & layout on launch:**
  - `config.toml` persists both `theme = "<name>"` and `layout = "<name>"` immediately whenever the user cycles with `T` or `t`.
  - Launching `gpuctl` restores both **before first paint** (defaulting to `theme = "obsidian"` and `layout = "focus"` only when unset or unknown, and migrating legacy `"dark"` → `"obsidian"`).

### 2.3 Spacing & Typography Rules
- Always put a single space between numbers and units (`1,867 RPM`, `298 W`, `live 3,136 out`, `CURVE  62% → 52%`).
- Right-align tabular numbers (`tok/s`, `W`, `%`, `°`, durations) so columns never jitter as digits change.
- Never show both a bordered `#control-bar` and a redundant `Footer()`.

---

## 3. Target Layout Architecture (`focus` Default)

```text
╭─ gpuctl ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╮
│ ● GEN  Qwen4-27B-Q4_K_M   [GPU0: RX 6800 16G]   [1 Focus] 2 Classic  3 Compact  4 Thermal     2.0s  16:02:06  [? Help] │
╰───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯

  DECODE                                    MEMORY & PRESSURE                         THERMAL · POWER · FAN
  ┏━━┓ ┏ ┓   ┏━┓                            CTX   61.4K / 98.3K  62%  ██████████░░░░  TEMP  JCT 80°  EDG 64°  MEM 59°   crit 110°
   ━━┫ ┗━┫   ┣━┓  tok/s  ▁▂▃▄▆▇▇█▇▆▆▇▇█     VRAM  14.6 / 24.0G   61%  █████████░░░░░  PWR   298W / 300W  ▅▆▇▇█▇█  2.42 GHz · 99% busy
  ┗━━┛   ┻ • ┗━┛  29.7 ───────●── 37.0      RAM   20.8 / 32.0G   65%  ████▓▓▓▓▓▒░░░░  FAN   62% · 1,867 RPM  CURVE → 52%  [balanced]
  live 3,136 out · prefill 1,842 tok/s      PSI   0.0% full · swap 1.2G · GTT 2.2G    PCIe  Gen4×16 · 32 GB/s · disk 110 / 33 MB/s
─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
╭─ [1 Temps] 2 Power  3 VRAM  4 Speed ──────────────────── min 53° max 81° ─ [1m ●5m 15m 1h] ─ 2.0s ─╮ ╭─ Recent requests (13) ── [/ filter] ─╮
│ 80° │                                      ▄▄█████▄▄                                          80°  │ │ 17:10  ● run   13.8K→193   27.2 t/s  │
│     │                                ▄▄███████████████████▄▄          ▄▄███                   79°  │ │        ▓▓▓▓▓░░░░░░░░░░░░░  11.1s     │
│     │                         ▄▄███████████████████████████████████████████                        │ │ 16:56  ✓ done  23.8K→465   20.4 t/s  │
│ 70° │                  ▄▄██████████████████████████████████████████████████                        │ │ 16:46  ✓ done  20.6K→478   30.8 t/s  │
│     │            ▄▄████████████████████████████████████████████████████████                        │ │ 16:33  ✓ done  24.7K→1.0K  19.1 t/s  │
│     │       ▄▄█████████████████████████████████████████████████████████████                        │ │ 16:18  ▲ lim   15.7K→597   27.4 t/s  │
│ 60° │ █████████████████████████████████████████████████████████████████████                   64°  │ │ 16:14  ✓ done  26.3K→580   18.3 t/s  │
│     │ ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒                   59°  │ │ 16:05  ✓ done  24.7K→1.0K  21.2 t/s  │
│     │ ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  ┄┄ fan 62% ┄┄┄┄┄ 62%  │ │ 15:56  ✓ done  17.1K→893   25.7 t/s  │
│ 50° │ ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░                        │ │ 15:52  ✓ done  6.6K→1.4K   20.7 t/s  │
│     └──────────────────────────────────────────────────────────────────────                        │ │ 15:46  ✓ done  25.5K→2.2K  21.7 t/s  │
│      -5m             -4m             -3m             -2m             -1m            now            │ │ 15:41  ✓ done  11.4K→1.2K  20.8 t/s  │
│      ━ edge  ━ junction  ━ mem   ┄ fan %   ▲ model swap   ⚡ throttle                              │ │ 15:29  ✓ done  20.0K→2.2K  21.1 t/s  │
╰────────────────────────────────────────────────────────────────────────────────────────────────────╯ ╰─ ↵ inspect · r phases/gantt · o log ─╯

╭─ Host CPU · 74% · 8c/16t · load 15.40 ─────────────────────────────────────────────────────────────╮ ╭─ Fan & Power Control ────────────────╮
│ ▆█▇▃ █▇▆▅ ▆▆▇▆ █▇▄█   [engine 9.2G | used 11.6G | cache 7.4G | free 3.8G]   swap 1.2/8.0G          │ │ ● CURVE   62% → 52%   CAP 300W       │
│ 0..3 4..7 8.11 12.15  █████████████▓▓▓▓▓▓▓▓▓▓▓▒▒▒▒▒▒▒░░░░░░░░░░░░░░░░░░░░   disk R 110  W 33 MB/s  │ │ quiet  [● balanced]  cool  precool   │
╰────────────────────────────────────────────────────────────────────────────────────────────────────╯ ╰─ c curve · e edit · w cap · a auto ──╯
 Space freeze · [ / ] span · v procs · g gate · t layout · T theme · Tab GPU · ? help · q quit
```

---

## 4. Detailed Component Specifications

### 4.1 Zone 0 — Unified Top Command Ribbon (`CommandRibbon`, height: 1–3 rows)
- **Replaces:** Textual's default `Header` + `StatusStrip` (saves 1–2 rows and removes duplicated model/host text).
- **Left:** Live state pill (`● GEN` mint / `● READ` cyan / `● IDLE` dim / `❚❚ FROZEN` amber), active model name, GPU selector pill (`[GPU0: RX 6800 16G]`, clickable / `Tab` to switch when multi-GPU).
- **Center:** Clickable inline layout tabs (`[1 Focus]  2 Classic  3 Compact  4 Thermal`).
- **Right:** Probe interval (`2.0s`), live clock (`HH:MM:SS`), and clickable `[? Help]` pill.
- **Alert state:** When `frozen` is active, show an unmistakable amber `❚❚ FROZEN` badge; when PSI full > 20% or fan emergency triggers, show a crimson pill (`▲ PSI 24%` / `▲ EMERGENCY 100%`).

### 4.2 Zone 1 — Borderless Hero Telemetry Band (`HeroBand`, height: 5 rows + bottom hairline)
Replaces the 2-row `HeroStrip` + 8-tile wall in `focus` layout (reclaiming **14 vertical rows** while keeping every key metric visible!). Uses `background: $bg_surface` and a single subtle horizontal hairline `border-bottom: solid $border_muted` — **zero inner box borders**.

Three equal-height columns (`1fr 1fr 1fr` with `1` col gap):
1. **DECODE (left):**
   - Large heavy-line `Digits` (`34.6`) + `tok/s` + 2-row inline sparkline (`Sparkline` right next to digits).
   - Session range marker (`29.7 ───────●── 37.0`) colored green→amber by position.
   - Footer line: `live 3,136 out · prefill 1,842 tok/s` (or `idle · last 34.6 tok/s · 2.1 J/1K`).
2. **MEMORY & PRESSURE (center):**
   - Four aligned, single-line segmented meters:
     - `CTX   61.4K / 98.3K  62%  ██████████░░░░` (indigo; yellow ≥75%, red ≥90%)
     - `VRAM  14.6 / 24.0G   61%  █████████░░░░░` (or `GTT` primary on APUs)
     - `RAM   20.8 / 32.0G   65%  ████▓▓▓▓▓▒░░░░` (segmented: engine anon / engine cache / used / page cache / free)
     - `PSI   0.0% full · swap 1.2G · GTT 2.2G` (turns amber >5%, crimson >20% full)
3. **THERMAL · POWER · FAN (right):**
   - Four crisp single-line telemetry rows:
     - `TEMP  JCT 80°  EDG 64°  MEM 59°   crit 110°` (each temp colored by distance to its crit; hides unsupported sensors on NVIDIA/Polaris)
     - `PWR   298 W / 300 W  ▅▆▇▇█▇█  2.42 GHz · 99%` (1-row inline micro-sparkline + active throttle tag `⚡ CAP` if throttling)
     - `FAN   62% · 1,867 RPM  CURVE → 52%  [balanced]` (omits RPM cleanly when `not has_fan_rpm`)
     - `PCIe  Gen4×16 · 32 GB/s · disk R 110 W 33 MB/s`

### 4.3 Zone 2 — Main Stage (`#body`, `height: 1fr`, 62% / 38% split)
- **Left: Multi-Metric Chart Panel (`ChartPanel`):**
  - **Eliminate `#graph-toolbar` completely** (saves 3 full rows and removes chunky gray Textual buttons).
  - Put interactive controls directly into the panel's **top border / 1-row inline header**:
    - Metric tabs: `[1 Temps]  2 Power  3 VRAM  4 Speed` (mouse-clickable + keyboard `1`-`4` or `M`).
    - Right side: `min 53° max 81°` + timeframe pills `[1m  ●5m  15m  1h]` + clickable `- 2.0s +` probe stepper.
  - Inside `ChartView`:
    - On `Temps` view, draw a subtle dotted/thin `fan %` overlay scaled onto the secondary axis (labeled `┄ fan 62%`) so thermal cause-and-effect is visible at a glance.
    - X-axis event markers (`▲ swap`, `⚡ throttle`, `! emerg`) along the bottom axis.
    - Clean bottom legend strip inside the panel (`━ edge  ━ junction  ━ mem  ┄ fan %`).
- **Right: Glanceable Request Feed (`RequestTable`):**
  - Top border title: `Recent requests (N)` with right-aligned `[/ filter]` indicator (shows active filter query when set).
  - Compact single-line rows (`16:56  ✓ done  23.8K→465  20.4 t/s`) using crisp state glyphs (`●` active mint, `✓` done muted, `▲` limit amber, `✕` cancel/fail crimson, `◆` compact orchid).
  - **Expanded active row:** When a request is currently `running` (`reading` or `generating`), render an inline 2nd line directly underneath showing a live segmented progress bar (`▓▓▓▓▓░░░░░  read 1.8s · gen 9.3s`).
  - Bottom border subtitle: `↵ inspect · r phases/gantt · o copy log` (removes the separate `Open log (copy path)` button slab, reclaiming 3 rows; `o` or clicking the border subtitle copies the log path).

### 4.4 Zone 3 — Compact Host & Control Dock (`#bottom-dock`, height: 4 rows, 62% / 38% split)
- **Left: `HostPanel` (compact equalizer):**
  - Border title: `Host CPU · 74% · 8c/16t · load 15.40` (border turns amber/red if memory PSI alerts).
  - **1-row vertical mini-equalizer** grouping cores in blocks of 4 (`▆█▇▃ █▇▆▅ ▆▆▇▆ █▇▄█`) with `0..3 4..7 8.11 12.15` labels underneath, colored by load (`<50%` mint/teal, `50–80%` amber, `>80%` coral). Scales cleanly from 4 to 64+ threads (wrapping or compacting to 1 char per thread).
  - Right of equalizer: segmented RAM legend + bar (`[engine | used | cache | free]`), `swap`, and `disk R/W` (or MoE offload strip `hit 94% · PCIe 12% · NVMe 180 MB/s` when Strata MoE metrics are present).
- **Right: Fan & Power Control Dock (`ControlDock` / refactored `Meters`):**
  - Border title: `Fan & Power Control` (turns crimson on emergency, amber on manual override).
  - Line 1: Mode pill (`● CURVE` / `AUTO` / `MANUAL` / `NATIVE`) + `62% → 52%` + `CAP 300 W` (dimmed if `not power_cap_write`).
  - Line 2: Clickable inline segmented profile pills (`quiet  [● balanced]  cool  precool`) — **styled as flat pills (`bg_pill` / `bg_pill_active`), not 3-row default Textual buttons**.
  - Bottom border subtitle: `c curve · e edit · w cap · a auto`.

### 4.5 Zone 4 — Quiet 1-Line Footer (`HintFooter`, height: 1 row)
- Replaces Textual's bulky `Footer()` with a 1-row, dimmed, left-aligned keyhint strip (`Space freeze · [ / ] span · v procs · g gate · t layout · T theme · Tab GPU · ? help · q quit`).
- Keeps every binding registered on `GpuCtlApp.BINDINGS` (with no duplicate descriptions) and routes `?` / `F1` to the full interactive `HelpModal`.

---

## 5. Responsive Behavior & Presets

- **Wide (`>= 130` cols):** Full 3-column `HeroBand`, 62/38 `#body` split, 62/38 `#bottom-dock` split.
- **Medium (`100–129` cols):** `HeroBand` stays 3-column with abbreviated labels (`JCT 80° E64° M59°`), `#body` switches to 55/45, `#bottom-dock` stays 2-column.
- **Narrow (`< 100` cols, SSH / phone):** `HeroBand` stacks vertically (3 compact rows), `#body` and `#bottom-dock` stack into a single scrollable column; `ChartPanel` gets `height: 16`.
- **Other presets (`t` cycles):**
  - `1 Focus` (default): The new Obsidian & Signal 3-zone layout above.
  - `2 Classic`: Preserves the 8-tile grid (`TileGrid`) restyled with the new Obsidian & Signal quiet borders and inline chart header.
  - `3 Compact`: Multi-GPU `CompactGpuStrip` + large `RequestTable` + chart, restyled with Obsidian & Signal tokens.
  - `4 Thermal`: `HeroBand` (or compact thermal tiles) + large chart + live `CurvePreview` with X-axis temperature ticks (`40° 60° 80° 100°`) + Fan & Power dock.

---

## 6. Bundled Real-Hardware Prerequisites (Must Fix First)

Before/alongside the UI work, fix the two remaining real-hardware bugs identified in review:

1. **Fix `_NVML_ARG_TYPES` in [gpuctl/backends/nvidia_nvml.py](../gpuctl/backends/nvidia_nvml.py#L135-L143):**
   - Change `nvmlDeviceGetPowerManagementLimitConstraints`, `nvmlDeviceGetPowerManagementLimit`, `nvmlDeviceGetPowerManagementDefaultLimit`, and `nvmlDeviceGetPowerUsage` from `_NVML_ULONG_PTR` to **`_NVML_UINT_PTR`**.
   - Change `nvmlDeviceSetPowerManagementLimit` from `ctypes.c_ulonglong` to **`ctypes.c_uint`**.
   - Keep `nvmlDeviceGetCurrentClocksEventReasons` as `_NVML_ULONG_PTR` (that one *is* `unsigned long long *` in `nvml.h`).
   - Add a unit test in `tests/test_nvml_backend.py` that verifies every `_NVML_ARG_TYPES` entry matches the exact `ctypes` pointer/scalar types passed by `NvmlBackend` (so fake-library tests can never mask a prototype mismatch again).
2. **Fix `drm` udev rule & `power1_cap` in [gpuctl/udev.py](../gpuctl/udev.py#L18-L19) and [packaging/99-gpuctl.rules](../packaging/99-gpuctl.rules):**
   - Change `DRIVER=="amdgpu"` → **`DRIVERS=="amdgpu"`** (plural) on the `SUBSYSTEM=="drm", KERNEL=="card*"` rule so it matches the parent PCI driver on real Linux kernels.
   - Add `/sys/class/hwmon/%k/power1_cap` to the hwmon `chmod g+w` command (ignoring missing files via `|| true` or a safe `/bin/sh -c` loop) so passwordless AMD power-cap writes work alongside `pwm1`/`pwm1_enable`.
   - Update `tests/test_udev.py` to assert both.

---

## 7. File-by-File Implementation Map

| File | Changes |
|---|---|
| `gpuctl/backends/nvidia_nvml.py` | Fix 5 power function prototypes in `_NVML_ARG_TYPES` (`_NVML_UINT_PTR` / `c_uint`). |
| `gpuctl/udev.py`, `packaging/99-gpuctl.rules` | Use `DRIVERS=="amdgpu"` on `drm` rule; include `power1_cap` in `chmod g+w`. |
| `gpuctl/dashboard_common.py` | Define and register real Textual `Theme` objects (`obsidian`, `high-contrast`, `colorblind-safe`) + theme-aware signal palette resolver for all 7 themes (`obsidian`, `textual-dark`, `nord`, `dracula`, `high-contrast`, `colorblind-safe`, `textual-light`). |
| `gpuctl/dashboard_panels.py` | Add `CommandRibbon` (Zone 0), `ControlDock` (Zone 3 right, flat segmented profile pills), and `HintFooter` (Zone 4); keep `StatusStrip`/`Meters` compatible for `classic` layout. |
| `gpuctl/dashboard_tiles.py` | Add `HeroBand` (Zone 1 borderless 3-column telemetry band) with cached DOM refs; add X-axis temperature ticks to `CurvePreview`. |
| `gpuctl/dashboard_host.py` | Upgrade `HostPanel` to 1-row grouped vertical CPU equalizer (`▁..█`) + segmented RAM/swap/PSI/MoE line. |
| `gpuctl/dashboard_requests.py` | Compact `13.8K→193  27.2 t/s` formatting, crisp state glyphs, 2-line expanded active progress bar, inline border footer (`o` copies log path; drop separate button slab). |
| `gpuctl/app.py`, `gpuctl/app_common.py`, `gpuctl/app_monitor.py`, `gpuctl/app_controls.py` | Compose the 4 zones; move metric/timeframe/probe controls into inline clickable chart header (remove `#graph-toolbar`); add subtle fan-% overlay on Temps chart; bind `o` to copy log path; wire alert border classes (`.alert-warn`, `.alert-crit`). |
| `gpuctl/styles.tcss` | Theme-driven stylesheet using Textual CSS variables (`$background`, `$surface`, `$panel`, `$primary`, `$warning`, `$error`, `$text-muted`) — no hardcoded dark-only backgrounds or borders — plus `.alert-warn`/`.alert-crit` borders, flat pill styling, responsive rules. |
| `tools/render_screenshots.py` | Re-render `assets/overview.png`, `assets/compact.png`, `assets/thermal.png`, `assets/processes.png`, `assets/tiles.png` in guaranteed truecolor (`COLORTERM=truecolor`, `obsidian` theme). |

---

## 8. Acceptance Criteria & Verification

1. **All tests pass:** `PYTHONPATH=. .venv/bin/pytest tests/ -q` passes 100%, including:
   - New `_NVML_ARG_TYPES` prototype-compatibility test (verifying `ctypes.byref(c_uint(0))` matches all 5 power functions).
   - Updated `test_udev.py` asserting `DRIVERS=="amdgpu"` and `power1_cap`.
   - Pilot layout tests verifying:
     - `CommandRibbon`, `HeroBand`, `ChartPanel` (with inline metric/timeframe/probe controls and zero `#graph-toolbar`), `RequestTable` (with expanded active row), `HostPanel` (vertical equalizer), `ControlDock`, and `HintFooter` mount and update cleanly across `focus`, `classic`, `compact`, and `thermal`.
     - Clicking inline metric tabs, timeframe pills, probe `-`/`+`, and profile pills triggers the exact same actions as keyboard shortcuts.
     - Alert classes (`.alert-warn` / `.alert-crit`) apply on PSI > 5% / > 20% and emergency fan mode.
     - All 4 responsive widths (`172×48`, `115×40`, `80×30`, `60×24`) render with zero crashes or clipped/overlapping widgets.
     - **Theme & layout registration and startup persistence:** `obsidian`, `high-contrast`, and `colorblind-safe` are registered Textual `Theme`s; cycling via `T` / `t` updates `app.theme` / `app.layout_name`, refreshes theme-aware chart/signal colors, and persists both to `config.toml`; instantiating a fresh `GpuCtlApp` immediately starts with the last persisted `(theme, layout)` pair (defaulting to `obsidian` / `focus` only when unset/invalid).
2. **Vertical efficiency check:** At `172×48` in `focus` layout, `ChartView` gets **≥ 22 interior plot rows** (vs ~11 rows in current `overview.png`).
3. **Visual sign-off:** Regenerated [assets/overview.png](../assets/overview.png), [assets/compact.png](../assets/compact.png), [assets/thermal.png](../assets/thermal.png), and [assets/processes.png](../assets/processes.png) render in full truecolor with crisp spacing, zero border-soup duplication, and no overlapping text.
