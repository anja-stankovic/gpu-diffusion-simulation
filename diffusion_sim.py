"""GPU pollution-diffusion simulation and risk analysis (PyCUDA).

Simulates pollution spreading across a 2D city grid on the GPU, tracks how long
each cell stays dangerous, and finds local hotspots per region.

Pipeline per time step:
    1. diffusion_step_kernel  - average with neighbours + decay
    2. apply_sources_kernel   - pin sources, drain cleaners
    3. count_danger_kernel    - accumulate per-cell danger steps

After the loop:
    count_ever_dangerous_kernel  - how many cells were ever dangerous
    region_hotspot_stats_kernel  - per-region mean/stddev + hotspot mask

Run:
    python diffusion_sim.py
"""

import math
import time

import numpy as np
import pycuda.autoinit  # noqa: F401  (initializes the CUDA context)
import pycuda.driver as cuda
from pycuda.compiler import SourceModule

# --- Simulation parameters -------------------------------------------------
TIME_STEPS = 100
DECAY = 0.01            # fraction of pollution lost per step
SOURCE_VALUE = 1.0      # concentration held at source cells
ABSORB_VALUE = 0.1      # max concentration a cleaner removes per step
DANGER_THRESHOLD = 0.3  # concentration at/above which a cell is "dangerous"

# --- Region analysis parameters --------------------------------------------
REGION_ROWS = 10        # R: region height (must divide H)
REGION_COLS = 10        # C: region width  (must divide W)
ALPHA = 1.0             # hotspot strictness: value > mean + ALPHA * stddev

# --- GPU launch configuration ----------------------------------------------
BLOCK_X = 16
BLOCK_Y = 16

# Cell types.
CELL_NORMAL = 0
CELL_SOURCE = 1
CELL_CLEANER = 2


def load_kernel(path, name):
    """Compile a single .cu file and return the named device function."""
    with open(path, "r") as f:
        return SourceModule(f.read()).get_function(name)


def build_scenario(H, W):
    """Create the initial concentration and cell-type grids.

    Two pollution sources (centre and upper-left quadrant) and a ring of
    cleaner cells around the border. Source/cleaner positions are created
    programmatically so they are reproducible across grid sizes.
    """
    conc = np.zeros((H, W), dtype=np.float32)
    cell_type = np.full((H, W), CELL_NORMAL, dtype=np.uint8)

    # Border ring acts as a cleaner (a clean outside environment).
    cell_type[0, :] = CELL_CLEANER
    cell_type[-1, :] = CELL_CLEANER
    cell_type[:, 0] = CELL_CLEANER
    cell_type[:, -1] = CELL_CLEANER

    # Two pollution sources, each seeded with the source concentration.
    sources = [(H // 2, W // 2), (H // 4, W // 4)]
    for (sy, sx) in sources:
        cell_type[sy, sx] = CELL_SOURCE
        conc[sy, sx] = np.float32(SOURCE_VALUE)

    return conc, cell_type


def run_simulation(H, W, steps, kernels):
    """Run the diffusion simulation on the GPU and return (danger_count,
    ever_dangerous_count, elapsed_seconds).
    """
    conc, cell_type = build_scenario(H, W)
    conc_next = np.zeros_like(conc)
    danger_count = np.zeros((H, W), dtype=np.int32)
    danger_counter = np.zeros(1, dtype=np.int32)

    conc_gpu = cuda.mem_alloc(conc.nbytes)
    conc_next_gpu = cuda.mem_alloc(conc_next.nbytes)
    cell_type_gpu = cuda.mem_alloc(cell_type.nbytes)
    danger_count_gpu = cuda.mem_alloc(danger_count.nbytes)
    danger_counter_gpu = cuda.mem_alloc(danger_counter.nbytes)

    cuda.memcpy_htod(conc_gpu, conc)
    cuda.memcpy_htod(conc_next_gpu, conc_next)
    cuda.memcpy_htod(cell_type_gpu, cell_type)
    cuda.memcpy_htod(danger_count_gpu, danger_count)
    cuda.memcpy_htod(danger_counter_gpu, danger_counter)

    block = (BLOCK_X, BLOCK_Y, 1)
    grid = (math.ceil(W / BLOCK_X), math.ceil(H / BLOCK_Y), 1)

    start = time.perf_counter()
    for _ in range(steps):
        kernels["diffusion"](
            conc_gpu, conc_next_gpu,
            np.int32(H), np.int32(W), np.float32(DECAY),
            block=block, grid=grid)
        # Swap buffers: the freshly written grid becomes current.
        conc_gpu, conc_next_gpu = conc_next_gpu, conc_gpu

        kernels["sources"](
            conc_gpu, cell_type_gpu,
            np.int32(H), np.int32(W),
            np.float32(SOURCE_VALUE), np.float32(ABSORB_VALUE),
            block=block, grid=grid)

        kernels["count_danger"](
            conc_gpu, danger_count_gpu,
            np.int32(H), np.int32(W), np.float32(DANGER_THRESHOLD),
            block=block, grid=grid)

    kernels["count_ever"](
        danger_count_gpu, np.int32(H), np.int32(W), danger_counter_gpu,
        block=block, grid=grid)
    cuda.Context.synchronize()
    elapsed = time.perf_counter() - start

    cuda.memcpy_dtoh(danger_count, danger_count_gpu)
    cuda.memcpy_dtoh(danger_counter, danger_counter_gpu)
    return danger_count, int(danger_counter[0]), elapsed


def analyze_regions(danger_count, H, W, R, C, alpha, kernel):
    """Compute per-region mean/stddev and a hotspot mask on the GPU.

    Requires H % R == 0 and W % C == 0. One CUDA block handles one region.
    """
    if H % R or W % C:
        raise ValueError(f"grid {H}x{W} must be divisible by region {R}x{C}")

    regions_per_row = W // C
    regions_per_col = H // R
    num_regions = regions_per_row * regions_per_col

    region_means = np.zeros(num_regions, dtype=np.float32)
    region_stddevs = np.zeros(num_regions, dtype=np.float32)
    is_hotspot = np.zeros((H, W), dtype=np.uint8)

    danger_count_gpu = cuda.mem_alloc(danger_count.nbytes)
    region_means_gpu = cuda.mem_alloc(region_means.nbytes)
    region_stddevs_gpu = cuda.mem_alloc(region_stddevs.nbytes)
    is_hotspot_gpu = cuda.mem_alloc(is_hotspot.nbytes)

    cuda.memcpy_htod(danger_count_gpu, danger_count)
    cuda.memcpy_htod(is_hotspot_gpu, is_hotspot)

    # Shared memory: one int copy of the region + one int/float scratch buffer.
    shared_bytes = (R * C) * np.int32().nbytes + (R * C) * np.float32().nbytes

    kernel(
        danger_count_gpu, region_means_gpu, region_stddevs_gpu, is_hotspot_gpu,
        np.float32(alpha),
        np.int32(H), np.int32(W), np.int32(R), np.int32(C),
        block=(C, R, 1),
        grid=(regions_per_row, regions_per_col, 1),
        shared=shared_bytes)
    cuda.Context.synchronize()

    cuda.memcpy_dtoh(region_means, region_means_gpu)
    cuda.memcpy_dtoh(region_stddevs, region_stddevs_gpu)
    cuda.memcpy_dtoh(is_hotspot, is_hotspot_gpu)
    return (region_means.reshape(regions_per_col, regions_per_row),
            region_stddevs.reshape(regions_per_col, regions_per_row),
            is_hotspot)


def main():
    kernels = {
        "diffusion": load_kernel("diffusion_step_kernel.cu",
                                 "diffusion_step_kernel"),
        "sources": load_kernel("apply_sources_kernel.cu",
                               "apply_sources_kernel"),
        "count_danger": load_kernel("count_danger_kernel.cu",
                                    "count_danger_kernel"),
        "count_ever": load_kernel("count_ever_dangerous_kernel.cu",
                                  "count_ever_dangerous_kernel"),
        "region": load_kernel("region_hotspot_stats_kernel.cu",
                              "region_hotspot_stats_kernel"),
    }

    # Task 1 requirement: benchmark several grid sizes.
    print(f"Benchmark ({TIME_STEPS} steps):")
    for H, W in [(10, 10), (100, 100), (1000, 1000)]:
        _, ever, elapsed = run_simulation(H, W, TIME_STEPS, kernels)
        print(f"  {H:>4}x{W:<4}  ever-dangerous cells: {ever:>8}  "
              f"time: {elapsed:.4f} s")

    # Region analysis on the medium grid.
    H, W = 100, 100
    danger_count, ever, _ = run_simulation(H, W, TIME_STEPS, kernels)
    means, stddevs, is_hotspot = analyze_regions(
        danger_count, H, W, REGION_ROWS, REGION_COLS, ALPHA, kernels["region"])

    print(f"\nRegion analysis ({H}x{W}, region {REGION_ROWS}x{REGION_COLS}):")
    print("  region means:\n", means)
    print("  region stddevs:\n", stddevs)
    print(f"  ever-dangerous cells: {ever}")
    print(f"  hotspot cells: {int(np.sum(is_hotspot))}")


if __name__ == "__main__":
    main()
