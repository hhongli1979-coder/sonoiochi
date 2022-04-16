/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "plugin/device/cpu/kernel/adaptive_max_pool_3d_grad_cpu_kernel.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"

namespace mindspore {
namespace kernel {
void AdaptiveMaxPool3dGradCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  const size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
  const size_t output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
  if (input_num != kInputNum) {
    MS_LOG(EXCEPTION) << "Input number is " << input_num << ", but MaskedSelectCPUKernel needs " << kInputNum
                      << " input.";
  }
  if (output_num != kOutputNum) {
    MS_LOG(EXCEPTION) << "Output number is " << output_num << ", but MaskedSelectCPUKernel needs " << kOutputNum
                      << " output.";
  }
  input_x_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  output_shape = input_x_shape;
  const size_t dim_num = input_x_shape.size();
  const size_t kDimNum4 = 4;
  const size_t kDimNum5 = 5;
  if (!(dim_num == kDimNum4 || dim_num == kDimNum5)) {
    MS_LOG(EXCEPTION) << "Input dimensions should be equal to 4 or 5, but got " << dim_num;
  }
  input_grad_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  if (input_grad_shape.size() != dim_num) {
    MS_LOG(EXCEPTION) << "Input grad dimensions should be same as input dimensions, but got "
                      << input_grad_shape.size();
  }
  const size_t kArgmaxIndex = 2;
  input_argmax_shape = AnfAlgo::GetInputDeviceShape(kernel_node, kArgmaxIndex);
  if (input_argmax_shape.size() != dim_num) {
    MS_LOG(EXCEPTION) << "Input indice dimensions should be same as input dimensions, but got "
                      << input_argmax_shape.size();
  }
  if (input_argmax_shape != input_grad_shape) {
    MS_LOG(EXCEPTION) << "Input grad shape should be same as input argmax.";
  }

  input_grad_dtype = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  input_x_dtype = AnfAlgo::GetInputDeviceDataType(kernel_node, 1);
  input_argmax_dtype = AnfAlgo::GetInputDeviceDataType(kernel_node, kArgmaxIndex);
  output_dtype = AnfAlgo::GetOutputDeviceDataType(kernel_node, 0);

  if (input_argmax_dtype != kNumberTypeInt32) {
    MS_LOG(EXCEPTION) << "Input indice dtype must be int32.";
  }
}

#define GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(N_DTYPE, DTYPE)                                                \
  {KernelAttr().AddInputAttr(N_DTYPE).AddInputAttr(kNumberTypeInt8).AddInputAttr(kNumberTypeInt32).AddOutputAttr(N_DTYPE),    \
   &AdaptiveMaxPool3dGradCpuKernelMod::LaunchKernel<DTYPE, int8_t>},                                                          \
  {KernelAttr().AddInputAttr(N_DTYPE).AddInputAttr(kNumberTypeInt16).AddInputAttr(kNumberTypeInt32).AddOutputAttr(N_DTYPE),   \
   &AdaptiveMaxPool3dGradCpuKernelMod::LaunchKernel<DTYPE, int16_t>},                                                         \
  {KernelAttr().AddInputAttr(N_DTYPE).AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(N_DTYPE),   \
   &AdaptiveMaxPool3dGradCpuKernelMod::LaunchKernel<DTYPE, int32_t>},                                                         \
  {KernelAttr().AddInputAttr(N_DTYPE).AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeInt32).AddOutputAttr(N_DTYPE),   \
   &AdaptiveMaxPool3dGradCpuKernelMod::LaunchKernel<DTYPE, int64_t>},                                                         \
  {KernelAttr().AddInputAttr(N_DTYPE).AddInputAttr(kNumberTypeUInt8).AddInputAttr(kNumberTypeInt32).AddOutputAttr(N_DTYPE),   \
   &AdaptiveMaxPool3dGradCpuKernelMod::LaunchKernel<DTYPE, uint8_t>},                                                         \
  {KernelAttr().AddInputAttr(N_DTYPE).AddInputAttr(kNumberTypeUInt16).AddInputAttr(kNumberTypeInt32).AddOutputAttr(N_DTYPE),  \
   &AdaptiveMaxPool3dGradCpuKernelMod::LaunchKernel<DTYPE, uint16_t>},                                                        \
  {KernelAttr().AddInputAttr(N_DTYPE).AddInputAttr(kNumberTypeUInt32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(N_DTYPE),  \
   &AdaptiveMaxPool3dGradCpuKernelMod::LaunchKernel<DTYPE, uint32_t>},                                                        \
  {KernelAttr().AddInputAttr(N_DTYPE).AddInputAttr(kNumberTypeUInt64).AddInputAttr(kNumberTypeInt32).AddOutputAttr(N_DTYPE),  \
   &AdaptiveMaxPool3dGradCpuKernelMod::LaunchKernel<DTYPE, uint64_t>},                                                        \
  {KernelAttr().AddInputAttr(N_DTYPE).AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeInt32).AddOutputAttr(N_DTYPE), \
   &AdaptiveMaxPool3dGradCpuKernelMod::LaunchKernel<DTYPE, float16>},                                                         \
  {KernelAttr().AddInputAttr(N_DTYPE).AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(N_DTYPE), \
   &AdaptiveMaxPool3dGradCpuKernelMod::LaunchKernel<DTYPE, float>},                                                           \
  {KernelAttr().AddInputAttr(N_DTYPE).AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeInt32).AddOutputAttr(N_DTYPE), \
   &AdaptiveMaxPool3dGradCpuKernelMod::LaunchKernel<DTYPE, double>}

std::vector<std::pair<KernelAttr, AdaptiveMaxPool3dGradCpuKernelMod::AdaptiveMaxPool3dGradFunc>> AdaptiveMaxPool3dGradCpuKernelMod::func_list_ = {
  GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt8, int8_t),
  GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt16, int16_t),
  GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt32, int32_t),
  GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeInt64, int64_t),
  GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt8, uint8_t),
  GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt16, uint16_t),
  GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt32, uint32_t),
  GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeUInt64, uint64_t),
  GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat16, float16),
  GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat32, float),
  GENERATE_ADAPTIVE_MAX_POOL_3D_GRAD_CPU_KERNEL_REG_INFO(kNumberTypeFloat64, double)};

std::vector<KernelAttr> AdaptiveMaxPool3dGradCpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, AdaptiveMaxPool3dGradFunc> &pair) { return pair.first; });
  return support_list;
}

template <typename T1, typename T2>
bool AdaptiveMaxPool3dGradCpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                                     const std::vector<AddressPtr> &workspace,
                                                     const std::vector<AddressPtr> &outputs) {
  auto input_grad = reinterpret_cast<T1 *>(inputs[0]->addr);
  auto input_argmax = reinterpret_cast<int32_t *>(inputs[2]->addr);
  auto output = reinterpret_cast<T2 *>(outputs[0]->addr);
  const int64_t output_num_data = std::accumulate(output_shape.begin(), output_shape.end(), static_cast<size_t>(1),
                                                  [=](size_t a, size_t b) { return a * b; });
  const T2 data_zero = static_cast<T2>(0);
  for (int64_t i = 0; i < output_num_data; ++i) {
    output[i] = data_zero;
  }
  const int64_t output_stride = output_shape.cend()[-1] * output_shape.cend()[-2] * output_shape.cend()[-3];
  const int64_t argmax_stride =
    input_argmax_shape.cend()[-1] * input_argmax_shape.cend()[-2] * input_argmax_shape.cend()[-3];

  auto shard_adaptive_max_pool_3d_grad = [&](int64_t start, int64_t end) {
    for (int64_t i = start; i < end; ++i) {
      output[input_argmax[i] + i / argmax_stride * output_stride] += static_cast<T2>(input_grad[i]);
    }
  };
  const int64_t input_num_data = std::accumulate(input_argmax_shape.begin(), input_argmax_shape.end(),
                                                 static_cast<size_t>(1), [=](size_t a, size_t b) { return a * b; });
  CPUKernelUtils::ParallelFor(shard_adaptive_max_pool_3d_grad, input_num_data);
  return true;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, AdaptiveMaxPool3dGrad, AdaptiveMaxPool3dGradCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore