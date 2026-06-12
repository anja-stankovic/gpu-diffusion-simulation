// Counts how many cells were dangerous at least once. Each thread checks one
// cell; if its danger_count is positive, it atomically bumps a single global
// counter.
extern "C" __global__
void count_ever_dangerous_kernel(const int* danger_count,
                                 int H,
                                 int W,
                                 int* danger_counter)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;  // column
    int i = blockIdx.y * blockDim.y + threadIdx.y;  // row
    if (i < H && j < W) {
        int idx = i * W + j;
        if (danger_count[idx] > 0)
            atomicAdd(danger_counter, 1);
    }
}
