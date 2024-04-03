/**
 * Copyright 2020-2023 Huawei Technologies Co., Ltd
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

#include "plugin/device/cpu/kernel/pack_cpu_kernel.h"
#include <thread>
#include <algorithm>
#include <string>
#include <map>
#include "plugin/device/cpu/hal/device/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
using complex64 = std::complex<float>;
using complex128 = std::complex<double>;
constexpr size_t kPackMinmumInputsNum = 2;
constexpr size_t kPackOutputsNum = 1;
}  // namespace

bool PackFwdCpuKernelMod::Init(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) {
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(EXCEPTION) << kernel_name_ << " does not support this kernel data type: " << kernel_attr;
  }
  kernel_func_ = func_list_[index].second;
  return true;
}

int PackFwdCpuKernelMod::Resize(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) {
  int ret = KernelMod::Resize(inputs, outputs);
  if (ret != KRET_OK) {
    return ret;
  }

  if (inputs.size() < kPackMinmumInputsNum) {
    MS_LOG(ERROR) << "For Stack, the size of inputs should be >= 2, but got " << inputs.size();
    return KRET_RESIZE_FAILED;
  }
  input_num_ = inputs.size() - 1;
  auto first_input_shape = inputs[kIndex0]->GetShapeVector();
  axis_ = inputs[input_num_]->GetValueWithCheck<int64_t>();
  if (axis_ < 0) {
    axis_ += (SizeToInt(first_input_shape.size()) + 1);
  }

  dims_behind_axis_ = 1;
  // calculate elements while dim >= axis
  for (size_t i = IntToSize(axis_); i < first_input_shape.size(); i++) {
    if (first_input_shape[i] > 0) {
      dims_behind_axis_ *= static_cast<size_t>(first_input_shape[i]);
    }
  }

  auto output_shape = outputs.at(kIndex0)->GetShapeVector();
  output_size_ = 1;
  for (size_t i = 0; i < output_shape.size(); i++) {
    output_size_ *= static_cast<size_t>(output_shape[i]);
  }
  return KRET_OK;
}
template <typename T>
bool PackFwdCpuKernelMod::LaunchKernel(const std::vector<kernel::KernelTensor *> &inputs,
                                       const std::vector<kernel::KernelTensor *> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), input_num_ + 1, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kPackOutputsNum, kernel_name_);
  auto *output = reinterpret_cast<char *>(outputs[0]->device_ptr());
  std::vector<char *> inputs_host;
  for (size_t i = 0; i < input_num_; i++) {
    (void)inputs_host.emplace_back(reinterpret_cast<char *>(inputs[i]->device_ptr()));
  }

  // multi-threading
  size_t input_size = output_size_;
  size_t dims_behind_axis = dims_behind_axis_;
  size_t copy_time = input_size / dims_behind_axis;
  size_t single_copy_size = dims_behind_axis * sizeof(T);
  auto task = [&](size_t start, size_t end) {
    for (size_t pos = start; pos < end; ++pos) {
      size_t cur_input_index = pos % this->input_num_;
      size_t local_idx = pos / this->input_num_;
      auto ret = memcpy_s(output + single_copy_size * pos, single_copy_size,
                          inputs_host[cur_input_index] + single_copy_size * local_idx, single_copy_size);
      if (ret != EOK) {
        MS_LOG(EXCEPTION) << "memcpy_s failed: " << ret;
      }
    }
  };
  ParallelLaunchAutoSearch(task, copy_time, this, &parallel_search_info_);
  return true;
}

#define PACK_CPU_KERNEL_ATTR(type_name, data_type)       \
  {                                                      \
    KernelAttr()                                         \
      .AddAllSameAttr(true, 1)                           \
      .AddInputAttr(type_name)                           \
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64) \
      .AddOutputAttr(type_name),                         \
      &PackFwdCpuKernelMod::LaunchKernel<data_type>      \
  }

std::vector<std::pair<KernelAttr, PackFwdCpuKernelMod::PackFunc>> PackFwdCpuKernelMod::func_list_ = {
  PACK_CPU_KERNEL_ATTR(kNumberTypeFloat16, float16),       PACK_CPU_KERNEL_ATTR(kNumberTypeFloat32, float),
  PACK_CPU_KERNEL_ATTR(kNumberTypeFloat64, double),        PACK_CPU_KERNEL_ATTR(kNumberTypeInt8, int8_t),
  PACK_CPU_KERNEL_ATTR(kNumberTypeInt16, int16_t),         PACK_CPU_KERNEL_ATTR(kNumberTypeInt32, int32_t),
  PACK_CPU_KERNEL_ATTR(kNumberTypeInt64, int64_t),         PACK_CPU_KERNEL_ATTR(kNumberTypeUInt8, uint8_t),
  PACK_CPU_KERNEL_ATTR(kNumberTypeUInt16, uint16_t),       PACK_CPU_KERNEL_ATTR(kNumberTypeUInt32, uint32_t),
  PACK_CPU_KERNEL_ATTR(kNumberTypeUInt64, uint64_t),       PACK_CPU_KERNEL_ATTR(kNumberTypeComplex64, complex64),
  PACK_CPU_KERNEL_ATTR(kNumberTypeComplex128, complex128), PACK_CPU_KERNEL_ATTR(kNumberTypeBool, bool)};

std::vector<KernelAttr> PackFwdCpuKernelMod::GetOpSupport() {
  static std::vector<KernelAttr> support_list;
  if (support_list.empty()) {
    (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                         [](const std::pair<KernelAttr, PackFunc> &pair) { return pair.first; });
  }
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, Stack, PackFwdCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
