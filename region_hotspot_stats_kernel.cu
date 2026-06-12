// Computes per-region mean and standard deviation of danger_steps, then marks
// local hotspots. One CUDA block processes exactly one R x C region.
//
// Shared memory layout (extern, sized by the host):
//   [0, n)      danger_copy : preserved int copy of the region's danger_steps
//   [n, 2n)     scratch     : reused as int (sum reduction) then float (squares)
// where n = R * C.
//
// Two correctness details that are easy to get wrong:
//   1. The block mean is broadcast to every thread via global memory after a
//      barrier; a per-thread local `mean` would be 0 for all threads but one.
//   2. The tree reduction is padded to the next power of two so it stays
//      correct when n (e.g. 10*10 = 100) is not a power of two.
extern "C" __global__
void region_hotspot_stats_kernel(
    const int* danger_steps,
    float* region_means,
    float* region_stddevs,
    unsigned char* is_hotspot,
    float alpha,
    int H, int W,
    int R, int C)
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

    // Distributed load: each thread copies its own element.
    danger_copy[local_idx] = in_bounds ? danger_steps[y * W + x] : 0;
    scratch_i[local_idx] = danger_copy[local_idx];
    __syncthreads();

    // --- Sum reduction (power-of-two padded) -------------------------------
    int p2 = 1;
    while (p2 < n) p2 <<= 1;
    for (int stride = p2 >> 1; stride > 0; stride >>= 1) {
        if (local_idx < stride && local_idx + stride < n)
            scratch_i[local_idx] += scratch_i[local_idx + stride];
        __syncthreads();
    }

    // Thread 0 publishes the mean; everyone reads it back after the barrier.
    if (local_idx == 0)
        region_means[region_idx] = (float)scratch_i[0] / n;
    __syncthreads();
    float mean = region_means[region_idx];

    // --- Squared deviations, then reduce -----------------------------------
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

    // --- Local hotspot classification --------------------------------------
    if (in_bounds) {
        float threshold = mean + alpha * stddev;
        is_hotspot[y * W + x] = (danger_copy[local_idx] > threshold) ? 1 : 0;
    }
}
