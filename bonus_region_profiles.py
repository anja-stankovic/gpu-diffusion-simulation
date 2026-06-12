"""Bonus: per-region-type hotspot analysis with constant-memory profiles.

Each region is assigned a type, and each type carries its own (alpha,
danger_threshold) profile. Profiles live in GPU constant memory; the kernel
looks up its block's profile via region_type[region_idx].

Run:
    python bonus_region_profiles.py
"""

import numpy as np
import pycuda.autoinit  # noqa: F401
import pycuda.driver as cuda
from pycuda.compiler import SourceModule

# --- Configuration ---------------------------------------------------------
H, W = 8, 8        # grid dimensions
R, C = 4, 4        # region dimensions (must divide H, W)
MAX_TYPES = 4      # must match #define MAX_TYPES in the kernel

REGIONS_PER_ROW = W // C
REGIONS_PER_COL = H // R
NUM_REGIONS = REGIONS_PER_ROW * REGIONS_PER_COL


def build_inputs():
    """Create the test danger_steps grid, region types, and type profiles."""
    danger_steps = np.array([
        [0, 1, 2, 3, 4, 5, 6, 7],
        [1, 2, 3, 4, 5, 6, 7, 8],
        [2, 3, 4, 5, 6, 7, 8, 9],
        [3, 4, 5, 6, 7, 8, 9, 10],
        [0, 0, 1, 1, 2, 2, 3, 3],
        [1, 1, 2, 2, 3, 3, 4, 4],
        [2, 2, 3, 3, 4, 4, 5, 5],
        [3, 3, 4, 4, 5, 5, 6, 6],
    ], dtype=np.int32)

    # One type per region (4 regions in this 8x8 / 4x4 layout).
    region_type = np.array([0, 1, 2, 3], dtype=np.int32)

    # Matches the RegionProfile struct (two float32 fields) in the kernel.
    profile_dtype = np.dtype([("alpha", np.float32),
                              ("danger_threshold", np.float32)])
    profiles = np.zeros(MAX_TYPES, dtype=profile_dtype)
    profiles[0] = (1.0, 3.0)
    profiles[1] = (1.5, 5.0)
    profiles[2] = (2.0, 2.0)
    profiles[3] = (1.2, 4.0)
    return danger_steps, region_type, profiles


def main():
    danger_steps, region_type, profiles = build_inputs()

    module = SourceModule(open("region_hotspot_bonus.cu").read())
    kernel = module.get_function("region_hotspot_stats_bonus_kernel")

    danger_steps_gpu = cuda.mem_alloc(danger_steps.nbytes)
    region_means_gpu = cuda.mem_alloc(NUM_REGIONS * np.float32().nbytes)
    region_stddevs_gpu = cuda.mem_alloc(NUM_REGIONS * np.float32().nbytes)
    is_hotspot_gpu = cuda.mem_alloc(H * W)  # uint8 mask, one byte per cell
    region_type_gpu = cuda.mem_alloc(region_type.nbytes)

    cuda.memcpy_htod(danger_steps_gpu, danger_steps)
    cuda.memcpy_htod(region_type_gpu, region_type)

    # Copy profiles into the kernel's __constant__ array.
    d_profiles = module.get_global("d_region_profiles")[0]
    cuda.memcpy_htod(d_profiles, profiles)

    shared_bytes = (R * C) * 4 + (R * C) * 4  # int copy + int/float scratch
    kernel(
        danger_steps_gpu, region_means_gpu, region_stddevs_gpu, is_hotspot_gpu,
        region_type_gpu,
        np.int32(H), np.int32(W), np.int32(R), np.int32(C),
        block=(C, R, 1),
        grid=(REGIONS_PER_ROW, REGIONS_PER_COL, 1),
        shared=shared_bytes)
    cuda.Context.synchronize()

    region_means = np.empty(NUM_REGIONS, dtype=np.float32)
    region_stddevs = np.empty(NUM_REGIONS, dtype=np.float32)
    is_hotspot = np.empty((H, W), dtype=np.uint8)
    cuda.memcpy_dtoh(region_means, region_means_gpu)
    cuda.memcpy_dtoh(region_stddevs, region_stddevs_gpu)
    cuda.memcpy_dtoh(is_hotspot, is_hotspot_gpu)

    print("Region means:", region_means)
    print("Region stddevs:", region_stddevs)
    print("Hotspot mask:")
    print(is_hotspot)


if __name__ == "__main__":
    main()
