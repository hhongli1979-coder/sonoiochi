/**
 * Copyright 2021 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * once_compute_thread_sizetributed under the License is
 * once_compute_thread_sizetributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
 * CONDITIONS OF ANY KIND, either express or implied. See the License for the
 * specific language governing permissions and limitations under the License.
 */

#include "plugin/device/cpu/kernel/sparse_segment_mean_grad_cpu_kernel.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kSparseSegmentMeanGradInputNum = 4;
constexpr size_t kSparseSegmentMeanGradOutputsNum = 1;
#define ADD_KERNEL(t1, t2, t3, t4, t5) \
  KernelAttr()                             \
    .AddInputAttr(kNumberType##t1)         \
    .AddInputAttr(kNumberType##t2)         \
    .AddInputAttr(kNumberType##t3)         \
    .AddInputAttr(kNumberType##t4)         \
    .AddOutputAttr(kNumberType##t5)
}  // namespace

void SparseSegmentMeanGradCPUKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  x_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  indices_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  segment_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 2);
  dim0_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 3);
  out_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
  x_dtype = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
}

bool SparseSegmentMeanGradCPUKernelMod::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                               const std::vector<kernel::AddressPtr> &,
                                               const std::vector<kernel::AddressPtr> &outputs) {
  if (x_dtype == kNumberTypeFloat32) {
    LaunchKernel<float>(inputs, outputs);
  } else if (x_dtype == kNumberTypeFloat64) {
    LaunchKernel<double>(inputs, outputs);
  } else {
    MS_EXCEPTION(TypeError) << "Data type is " << TypeIdLabel(x_dtype) << " which is not supported.";
  }
  return true;
}

template <typename T>
void SparseSegmentMeanGradCPUKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                                     const std::vector<AddressPtr> &outputs) {
  size_t n = std::accumulate(x_shape.begin(), x_shape.end(), 1, std::multiplies<int>())/x_shape[0];
  size_t m = std::accumulate(segment_shape.begin(), segment_shape.end(), 1, std::multiplies<int>());
  size_t p = std::accumulate(out_shape.begin(), out_shape.end(), 1, std::multiplies<int>());
  int32_t k = *reinterpret_cast<int32_t*>(inputs[3]->addr);
  auto x_shape0 = static_cast<int32_t>(x_shape[0]);
  auto dataptr = reinterpret_cast<T *>(inputs[0]->addr);
  auto indicesptr = reinterpret_cast<int32_t *>(inputs[1]->addr);
  auto segment_idsptr = reinterpret_cast<int32_t *>(inputs[2]->addr);
  auto resultptr = reinterpret_cast<int32_t *>(outputs[0]->addr);

  for (size_t i = 0; i < p; i++) {
    resultptr[i] = 0.;
  }
  for (size_t i = 1; i < m; i++) {
    if (segment_idsptr[i] < segment_idsptr[i - 1]) {
      MS_EXCEPTION(ValueError) << "Input2 should be sorted.";
    }
  }
  for (size_t i = 0; i < m; i++) {
    if (indicesptr[i] >= k) {
      MS_EXCEPTION(ValueError) <<"Input1 out of range.";
    }
    if (segment_idsptr[i] >= x_shape0) {
      MS_EXCEPTION(ValueError) <<"Input2 out of range.";
    }
  }
  int beginindex = segment_idsptr[0];
  size_t countnum = 1;
  for (size_t i = 1; i < m; i++) {
    if (segment_idsptr[i] != beginindex) {
      for (size_t j = 1; j <= countnum; j++) {
        for (size_t l = 0; l < n; l++) {
          resultptr[indicesptr[i - j] * n + l] = dataptr[beginindex * n + l] / (T)(countnum);
        }
      }
      beginindex = segment_idsptr[i];
      countnum = 1;
    } else {
      countnum++;
    }
  }

  int i = m;
  for (size_t j = 1; j <= countnum; j++) {
    for (size_t l = 0; l < n; l++) {
      resultptr[indicesptr[i - j] * n + l] = dataptr[beginindex * n + l] / (T)(countnum);
    }
  }
  }

std::vector<KernelAttr> SparseSegmentMeanGradCPUKernelMod::GetOpSupport() {
  static std::vector<KernelAttr> kernel_attr_list = {ADD_KERNEL(Float32, Int32, Int32, Int32, Float32),
                                                     ADD_KERNEL(Float64, Int32, Int32, Int32, Float64)};

  return kernel_attr_list;
}
MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, SparseSegmentMeanGrad, SparseSegmentMeanGradCPUKernelMod);
}  // namespace kernel
}  // namespace mindspore
