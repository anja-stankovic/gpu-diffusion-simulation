// Per-step danger accumulator. For each cell, if the current concentration is
// at or above danger_threshold, increment that cell's danger_count. Called
// every simulation step after diffusion and sources.
extern "C" __global__
void count_danger_kernel(const float* conc,
                         int* danger_count,
                         int H,
                         int W,
                         float danger_threshold)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;  // column
    int i = blockIdx.y * blockDim.y + threadIdx.y;  // row
    if (i < H && j < W) {
        int idx = i * W + j;
        if (conc[idx] >= danger_threshold)
            danger_count[idx] += 1;
    }
}
