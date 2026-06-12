// Applies pollution sources and cleaners after diffusion.
//   cell_type == 1 (source)  -> concentration pinned to source_value
//   cell_type == 2 (cleaner) -> concentration reduced by absorb_value (min 0)
extern "C" __global__
void apply_sources_kernel(float* conc,
                          const unsigned char* cell_type,
                          int H,
                          int W,
                          float source_value,
                          float absorb_value)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    int idx = y * W + x;
    unsigned char type = cell_type[idx];

    if (type == 1) {
        conc[idx] = source_value;
    } else if (type == 2) {
        float val = conc[idx] - absorb_value;
        conc[idx] = (val > 0.0f) ? val : 0.0f;
    }
}
