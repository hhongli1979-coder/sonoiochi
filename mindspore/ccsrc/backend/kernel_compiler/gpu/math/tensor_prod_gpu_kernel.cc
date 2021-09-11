
#include "backend/kernel_compiler/gpu/math/tensor_prod_gpu_kernel.h"

namespace mindspore {
namespace kernel {
MS_REG_GPU_KERNEL_ONE(TensorProd, KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
                      TensorProdGpuKernel, float)

MS_REG_GPU_KERNEL_ONE(TensorProd, KernelAttr().AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32),
                      TensorProdGpuKernel, int)
}  // namespace kernel
}  // namespace mindspore

