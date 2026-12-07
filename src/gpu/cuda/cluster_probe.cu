#include <cuda_runtime.h>

namespace seppia::gpu::detail {
namespace {

__global__ void cluster_probe_kernel() {}

}  // namespace

int max_potential_cluster_size(int device_index) {
    int max_cluster = 0;
#if CUDART_VERSION >= 11080
    int prev_device = -1;
    const bool switched = (cudaGetDevice(&prev_device) == cudaSuccess && prev_device != device_index);
    if (switched && cudaSetDevice(device_index) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    if (cudaFuncSetAttribute(cluster_probe_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed,
                             1) != cudaSuccess) {
        (void)cudaGetLastError();
    } else {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(16, 1, 1);
        cfg.blockDim = dim3(128, 1, 1);
        if (cudaOccupancyMaxPotentialClusterSize(&max_cluster, cluster_probe_kernel, &cfg) !=
            cudaSuccess) {
            (void)cudaGetLastError();
            max_cluster = 0;
        }
    }
    if (switched) (void)cudaSetDevice(prev_device);
#else
    (void)device_index;
#endif
    return max_cluster;
}

}  // namespace seppia::gpu::detail
