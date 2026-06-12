# GPU Pollution Diffusion Simulation

A GPU-accelerated simulation of pollution spreading across a 2D city grid, with per-cell risk tracking and per-region hotspot detection, implemented with custom CUDA kernels via PyCUDA.

## What it does

The city is modeled as a 2D grid of cells. Each step, pollution diffuses to neighbouring cells, decays slightly, and is reinforced at source cells or removed at cleaner cells. The simulation tracks how long each cell stays above a danger threshold, counts how many cells were ever dangerous, and identifies *local hotspots* — cells whose risk stands out within their region.

## How it works

Each simulation step runs three GPU kernels over the whole grid:

1. **`diffusion_step_kernel`** — every cell becomes the average of itself and its four neighbours (out-of-grid neighbours count as 0), then loses a `decay` fraction. Uses double buffering so reads and writes never collide.
2. **`apply_sources_kernel`** — source cells are pinned to a fixed concentration; cleaner cells have their concentration reduced (floored at 0).
3. **`count_danger_kernel`** — increments a per-cell counter whenever a cell is at or above the danger threshold.

After the loop:

- **`count_ever_dangerous_kernel`** counts cells that were dangerous at least once, using a single atomic counter.
- **`region_hotspot_stats_kernel`** divides the grid into fixed-size regions (one CUDA block per region), and uses **shared memory with a tree reduction** to compute each region's mean and standard deviation of danger time. A cell is a hotspot if its danger time exceeds `mean + alpha * stddev`.

Two implementation details worth calling out, because they are easy to get wrong:

- The region mean is **broadcast to all threads** through global memory after a barrier before computing variance — a per-thread local mean would be zero for every thread except one.
- The tree reduction is **padded to the next power of two**, so it stays correct for region sizes that are not powers of two (e.g. 10×10 = 100).

### Bonus: per-region-type profiles

`bonus_region_profiles.py` + `region_hotspot_bonus.cu` extend the analysis so each region *type* has its own `(alpha, danger_threshold)` profile. Profiles are stored in GPU **constant memory** (`__constant__ RegionProfile d_region_profiles[]`) and selected per block via a `region_type` array.

## Prerequisites

- An NVIDIA GPU with a working CUDA toolkit (`nvcc` on the path).
- Python 3.8+
- Install dependencies:

```bash
pip install -r requirements.txt
```

## Running

```bash
python diffusion_sim.py          # main simulation + benchmark + region analysis
python bonus_region_profiles.py  # bonus: constant-memory region profiles
```

`diffusion_sim.py` benchmarks several grid sizes and then prints region statistics.

## Example output

```
Benchmark (100 steps):
    10x10     ever-dangerous cells:        4  time: 0.0123 s
   100x100    ever-dangerous cells:      812  time: 0.0461 s
  1000x1000   ever-dangerous cells:    61040  time: 0.5532 s

Region analysis (100x100, region 10x10):
  region means:
   [[...]]
  region stddevs:
   [[...]]
  ever-dangerous cells: 812
  hotspot cells: 137
```

> Numbers above are illustrative; actual values depend on your GPU and the scenario parameters.

## Configuration

Key parameters live at the top of `diffusion_sim.py`:

| Parameter | Meaning |
| --- | --- |
| `TIME_STEPS` | number of simulation steps |
| `DECAY` | fraction of pollution lost per step |
| `SOURCE_VALUE` | concentration held at source cells |
| `ABSORB_VALUE` | amount a cleaner removes per step |
| `DANGER_THRESHOLD` | concentration at/above which a cell is dangerous |
| `REGION_ROWS` / `REGION_COLS` | region size (must divide the grid) |
| `ALPHA` | hotspot strictness: `value > mean + ALPHA * stddev` |