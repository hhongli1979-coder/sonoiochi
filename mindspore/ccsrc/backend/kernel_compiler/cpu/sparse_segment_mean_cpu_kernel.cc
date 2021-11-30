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

#include "backend/kernel_compiler/cpu/sparse_segment_mean_cpu_kernel.h"
#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kSparseSegmentMeanInputNum = 3;
constexpr size_t kSparseSegmentMeanOutputsNum = 1;
}  // namespace

void SparseSegmentMeanCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);
  x_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  indices_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  segment_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 2);
  out_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
  x_dtype = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
}

bool SparseSegmentMeanCPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs,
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
void SparseSegmentMeanCPUKernel::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                              const std::vector<AddressPtr> &outputs){
  size_t n = std::accumulate(x_shape.begin(), x_shape.end(), 1, std::multiplies<int>())/x_shape[0];
  size_t m = std::accumulate(segment_shape.begin(), segment_shape.end(), 1, std::multiplies<int>());
  size_t k = std::accumulate(out_shape.begin(), out_shape.end(), 1, std::multiplies<int>());
  auto x_shape0 = static_cast<int32_t>(x_shape[0]);
  auto dataptr = reinterpret_cast<T *>(inputs[0]->addr);
  auto indicesptr = reinterpret_cast<int32_t *>(inputs[1]->addr);
  auto segment_idsptr = reinterpret_cast<int32_t *>(inputs[2]->addr);
  auto resultptr = reinterpret_cast<T *>(outputs[0]->addr);
  for (size_t i = 0; i < k; i++) {
    resultptr[i] = 0.;
  }
  for (size_t i = 1; i < m; i++) {
    if (segment_idsptr[i] < segment_idsptr[i - 1]) {
      MS_EXCEPTION(ValueError) << "Input2 should be sorted.";
    }
  }
  for (size_t i = 0; i < m; i++) {
    if (indicesptr[i] >= x_shape0) {
      MS_EXCEPTION(ValueError) <<"Input1 out of range.";
    }
  }
  int oldindex = -1;
  int countnum = 0;
  for (size_t i = 0; i < m; i++) {
    if (oldindex == segment_idsptr[i]) {
      countnum++;
    } else {
      if (countnum != 0) {
        for (size_t j = 0; j < n; j++) {
          resultptr[j + oldindex * n] /= (T)countnum;
        }
      }
      countnum = 1;
      oldindex = segment_idsptr[i];
      for (size_t j = 0; j < n; j++) {
        resultptr[j + oldindex * n] = 0.;
      }
    }
    for (size_t j = 0; j < n; j++) {
      resultptr[j + oldindex * n] += dataptr[j + indicesptr[i] * n];
    }
  }
  if (countnum != 0) {
    for (size_t j = 0; j < n; j++) {
      resultptr[j + oldindex * n] /= (T)countnum;
    }
  }
}

}  // namespace kernel
}  // namespace mindspore
