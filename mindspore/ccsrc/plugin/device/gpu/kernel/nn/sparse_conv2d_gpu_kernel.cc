#include "plugin/device/gpu/kernel/nn/sparse_conv2d_gpu_kernel.h"

namespace mindspore {
namespace kernel {
MS_REG_GPU_KERNEL_ONE(
  SparseConv2D,
  KernelAttr().AddInputAttr(kNumberTypeFloat64)
    .AddInputAttr(kNumberTypeFloat64)
    .AddOutputAttr(kNumberTypeFloat64),
  SparseConv2DGpuKernelMod, double)

MS_REG_GPU_KERNEL_ONE(
  SparseConv2D,
  KernelAttr().AddInputAttr(kNumberTypeFloat32)
    .AddInputAttr(kNumberTypeFloat32)
    .AddOutputAttr(kNumberTypeFloat32),
  SparseConv2DGpuKernelMod, float)

MS_REG_GPU_KERNEL_ONE(
  SparseConv2D,
  KernelAttr().AddInputAttr(kNumberTypeFloat16)
    .AddInputAttr(kNumberTypeFloat16)
    .AddOutputAttr(kNumberTypeFloat16),
  SparseConv2DGpuKernelMod, float)

MS_REG_GPU_KERNEL_ONE(
  SparseConv2D,
  KernelAttr().AddInputAttr(kNumberTypeInt64)
    .AddInputAttr(kNumberTypeInt64)
    .AddOutputAttr(kNumberTypeInt64),
  SparseConv2DGpuKernelMod, int)

MS_REG_GPU_KERNEL_ONE(
  SparseConv2D,
  KernelAttr().AddInputAttr(kNumberTypeInt32)
    .AddInputAttr(kNumberTypeInt32)
    .AddOutputAttr(kNumberTypeInt32),
  SparseConv2DGpuKernelMod, int)

MS_REG_GPU_KERNEL_ONE(
  SparseConv2D,
  KernelAttr().AddInputAttr(kNumberTypeInt16)
    .AddInputAttr(kNumberTypeInt16)
    .AddOutputAttr(kNumberTypeInt16),
  SparseConv2DGpuKernelMod, int)

}  // namespace kernel
}  // namespace mindspore
