#include "plugin/device/gpu/kernel/math/sparse_batch_matmul_gpu_kernel.h"

namespace mindspore {
namespace kernel {
MS_REG_GPU_KERNEL_ONE(
  SparseBatchMatMul,
  KernelAttr().AddInputAttr(kNumberTypeFloat64)
    .AddInputAttr(kNumberTypeFloat64)
    .AddOutputAttr(kNumberTypeFloat64),
  SparseBatchMatMulGpuKernelMod, double)

MS_REG_GPU_KERNEL_ONE(
  SparseBatchMatMul,
  KernelAttr().AddInputAttr(kNumberTypeFloat32)
    .AddInputAttr(kNumberTypeFloat32)
    .AddOutputAttr(kNumberTypeFloat32),
  SparseBatchMatMulGpuKernelMod, float)

MS_REG_GPU_KERNEL_ONE(
  SparseBatchMatMul,
  KernelAttr().AddInputAttr(kNumberTypeFloat16)
    .AddInputAttr(kNumberTypeFloat16)
    .AddOutputAttr(kNumberTypeFloat16),
  SparseBatchMatMulGpuKernelMod, float)

MS_REG_GPU_KERNEL_ONE(
  SparseBatchMatMul,
  KernelAttr().AddInputAttr(kNumberTypeInt64)
    .AddInputAttr(kNumberTypeInt64)
    .AddOutputAttr(kNumberTypeInt64),
  SparseBatchMatMulGpuKernelMod, int)

MS_REG_GPU_KERNEL_ONE(
  SparseBatchMatMul,
  KernelAttr().AddInputAttr(kNumberTypeInt32)
    .AddInputAttr(kNumberTypeInt32)
    .AddOutputAttr(kNumberTypeInt32),
  SparseBatchMatMulGpuKernelMod, int)

MS_REG_GPU_KERNEL_ONE(
  SparseBatchMatMul,
  KernelAttr().AddInputAttr(kNumberTypeInt16)
    .AddInputAttr(kNumberTypeInt16)
    .AddOutputAttr(kNumberTypeInt16),
  SparseBatchMatMulGpuKernelMod, int)

}  // namespace kernel
}  // namespace mindspore
