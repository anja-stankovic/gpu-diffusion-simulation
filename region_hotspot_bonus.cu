// Bonus: same per-region statistics as region_hotspot_stats_kernel, but each
// region uses a per-type profile (alpha, danger_threshold) stored in constant
// memory. region_type[region_idx] selects the profile for a block.
//
// Carries the same two fixes as the base kernel: the mean is broadcast to all
// threads through global memory after a barrier, and the tree reduction is
// padded to the next power of two so non-power-of-two regions are correct.

#define MAX_TYPES 4

typedef struct {
    float alpha;
    float danger_threshold;
} RegionProfile;

// Per-type profiles live in constant memory; filled from the host.
__constant__ RegionProfile d_region_profiles[MAX_TYPES];

extern "C" __global__
void region_hotspot_stats_bonus_kernel(
    const int* danger_steps,
    float* region_means,
    float* region_stddevs,
    unsigned char* is_hotspot,
    const int* region_type,
    int H, int W, int R, int C)
{
    int regions_per_row = W / C;

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int region_x = blockIdx.x;
    int region_y = blockIdx.y;
    int region_idx = region_y * regions_per_row + region_x;

    int x = region_x * C + tx;
    int y = region_y * R + ty;
    int local_idx = ty * C + tx;
    int n = R * C;
    bool in_bounds = (x < W && y < H);

    extern __shared__ int sh[];
    int* danger_copy = sh;        // preserved region copy
    int* scratch_i = &sh[n];      // sum reduction scratch
    float* scratch_f = (float*)&sh[n];

    danger_copy[local_idx] = in_bounds ? danger_steps[y * W + x] : 0;
    scratch_i[local_idx] = danger_copy[local_idx];
    __syncthreads();

    // Sum reduction (power-of-two padded).
    int p2 = 1;
    while (p2 < n) p2 <<= 1;
    for (int stride = p2 >> 1; stride > 0; stride >>= 1) {
        if (local_idx < stride && local_idx + stride < n)
            scratch_i[local_idx] += scratch_i[local_idx + stride];
        __syncthreads();
    }

    if (local_idx == 0)
        region_means[region_idx] = (float)scratch_i[0] / n;
    __syncthreads();
    float mean = region_means[region_idx];

    // Squared deviations, then reduce.
    scratch_f[local_idx] =
        in_bounds ? (danger_copy[local_idx] - mean) * (danger_copy[local_idx] - mean)
                  : 0.0f;
    __syncthreads();

    for (int stride = p2 >> 1; stride > 0; stride >>= 1) {
        if (local_idx < stride && local_idx + stride < n)
            scratch_f[local_idx] += scratch_f[local_idx + stride];
        __syncthreads();
    }

    if (local_idx == 0)
        region_stddevs[region_idx] = sqrtf(scratch_f[0] / n);
    __syncthreads();
    float stddev = region_stddevs[region_idx];

    // Per-type thresholds from constant memory.
    RegionProfile profile = d_region_profiles[region_type[region_idx]];
    if (in_bounds) {
        int value = danger_copy[local_idx];
        bool above_floor = value > profile.danger_threshold;
        bool local_outlier = value > mean + profile.alpha * stddev;
        is_hotspot[y * W + x] = (above_floor && local_outlier) ? 1 : 0;
    }
}
