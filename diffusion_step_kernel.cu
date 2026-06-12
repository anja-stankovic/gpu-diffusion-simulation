// One diffusion + decay step. Each thread updates a single grid cell to the
// average of itself and its 4 neighbours (out-of-grid neighbours count as 0),
// then loses a `decay` fraction. Reads from `conc`, writes to `conc_next`
// (double buffering avoids in-place read/write races).
extern "C" __global__
void diffusion_step_kernel(const float* conc,
                           float* conc_next,
                           int H,
                           int W,
                           float decay)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;  // column
    int y = blockIdx.y * blockDim.y + threadIdx.y;  // row
    if (x >= W || y >= H) return;

    int idx = y * W + x;
    float center = conc[idx];
    float up    = (y > 0)     ? conc[(y - 1) * W + x] : 0.0f;
    float down  = (y < H - 1) ? conc[(y + 1) * W + x] : 0.0f;
    float left  = (x > 0)     ? conc[y * W + (x - 1)] : 0.0f;
    float right = (x < W - 1) ? conc[y * W + (x + 1)] : 0.0f;

    // Average of the cell and its four neighbours, then apply decay.
    float avg = (center + up + down + left + right) * 0.2f;
    conc_next[idx] = avg * (1.0f - decay);
}
