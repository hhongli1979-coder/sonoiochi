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

#include "plugin/device/cpu/kernel/unstack_cpu_kernel.h"
#include <map>
#include <tuple>
#include "plugin/device/cpu/hal/device/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
using complex64 = std::complex<float>;
using complex128 = std::complex<double>;
constexpr size_t kUnstackInputsNum = 2;
constexpr size_t kUnstackOutputsMinNum = 1;
constexpr size_t kUnstackWorkspaceMinNum = 1;
constexpr size_t kMaxDataSize = 2147483648;  // 2GB
}  // namespace

bool UnstackCpuKernelMod::Init(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) {
  if (inputs.size() != kUnstackInputsNum) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the number of inputs must be " << kUnstackInputsNum
                      << ", but got " << inputs.size();
  }

  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto support_list = GetOpSupport();
  auto [is_match, index] = MatchKernelAttr(kernel_attr, support_list);
  if (!is_match) {
    MS_LOG(ERROR) << "Unstack does not support this kernel data type: " << kernel_attr;
    return false;
  }
  kernel_func_ = std::get<1>(func_list_[index]);
  const size_t kTwoIdx = 2;
  init_io_func_ = std::get<kTwoIdx>(func_list_[index]);

  return true;
}

int UnstackCpuKernelMod::Resize(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) {
  int ret = KernelMod::Resize(inputs, outputs);
  if (ret != 0) {
    return ret;
  }

  input_size_ = 1;
  unstack_param_.pre_dims_ = 1;
  unstack_param_.axis_dim_ = 1;
  unstack_param_.after_dims_ = 1;
  unstack_param_.axis_ = inputs[kIndex1]->GetValueWithCheck<int64_t>();

  auto input_shape = inputs[0]->GetShapeVector();
  int32_t shape_size = SizeToInt(input_shape.size());
  if (unstack_param_.axis_ < -shape_size || unstack_param_.axis_ >= shape_size) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the `axis` should be in [" << -shape_size << ", " << shape_size
                      << "), but got " << unstack_param_.axis_;
  }
  if (unstack_param_.axis_ < 0) {
    unstack_param_.axis_ += input_shape.size();
  }
  output_num_ = input_shape[unstack_param_.axis_];
  unstack_param_.num_ = SizeToInt(output_num_);

  for (size_t i = 0; i < input_shape.size(); i++) {
    if (i < IntToSize(unstack_param_.axis_)) {
      unstack_param_.pre_dims_ *= LongToInt(input_shape[i]);
    } else if (i > IntToSize(unstack_param_.axis_)) {
      unstack_param_.after_dims_ *= LongToInt(input_shape[i]);
    } else {
      unstack_param_.axis_dim_ = LongToInt(input_shape[i]);
    }
    input_size_ *= LongToSize(input_shape[i]);
  }
  init_io_func_(this);

  return KRET_OK;
}

bool UnstackCpuKernelMod::Launch(const std::vector<kernel::KernelTensor *> &inputs,
                                 const std::vector<kernel::KernelTensor *> &workspace,
                                 const std::vector<kernel::KernelTensor *> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kUnstackInputsNum, kernel_name_);
  if (outputs.size() < kUnstackOutputsMinNum || workspace.size() < kUnstackWorkspaceMinNum) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', the number of outputs and workspaces must be at least 1, but got the number of outputs: "
                      << outputs.size() << " and the number of workspaces: " << workspace.size();
  }
  return kernel_func_(this, inputs, workspace, outputs);
}

template <typename T>
bool UnstackCpuKernelMod::LaunchKernel(const std::vector<KernelTensor *> &inputs,
                                       const std::vector<kernel::KernelTensor *> &workspace,
                                       const std::vector<KernelTensor *> &outputs) {
  const auto *input = reinterpret_cast<unsigned char *>(inputs[0]->device_ptr());
  auto **outputs_host = reinterpret_cast<unsigned char **>(workspace[0]->device_ptr());
  for (size_t i = 0; i < outputs.size(); i++) {
    outputs_host[i] = reinterpret_cast<unsigned char *>(outputs[i]->device_ptr());
  }

  size_t total_size = input_size_ * sizeof(T);
  if (total_size >= kMaxDataSize) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the input data size cannot larger than 2GB, but got "
                      << total_size << " bytes";
  }
  int data_size = SizeToInt(sizeof(T));
  int copy_size = unstack_param_.after_dims_ * data_size;
  int cp_ret = EOK;
  auto task = [this, input, outputs_host, data_size, copy_size, &cp_ret](size_t start, size_t end) {
    for (size_t i = start; i < end; i++) {
      int n = SizeToInt(i) / unstack_param_.axis_dim_;
      int c = SizeToInt(i) % unstack_param_.axis_dim_;
      int in_offset = n * unstack_param_.axis_dim_ * unstack_param_.after_dims_ + c * unstack_param_.after_dims_;
      int out_offset = n * unstack_param_.after_dims_;
      auto ret =
        memcpy_s(outputs_host[c] + out_offset * data_size, copy_size, input + in_offset * data_size, copy_size);
      if (ret != EOK && cp_ret == EOK) {
        cp_ret = ret;
      }
    }
  };
  ParallelLaunchAutoSearch(task, IntToSize(unstack_param_.num_ * unstack_param_.pre_dims_), this,
                           &parallel_search_info_);
  if (cp_ret != EOK) {
    MS_LOG(EXCEPTION) << "For " << kernel_name_ << ", memcpy error, errorno: " << cp_ret;
  }
  return true;
}

#define UNSTACK_CPU_KERNEL_ATTR(type_name, data_type)                                            \
  {                                                                                              \
    KernelAttr()                                                                                 \
      .AddAllSameAttr(true, 1)                                                                   \
      .AddInputAttr(type_name)                                                                   \
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)                                         \
      .AddOutputAttr(type_name),                                                                 \
      &UnstackCpuKernelMod::LaunchKernel<data_type>, &UnstackCpuKernelMod::InitIOSize<data_type> \
  }

std::vector<std::tuple<KernelAttr, UnstackCpuKernelMod::UnstackFunc, UnstackCpuKernelMod::InitIOFunc>>
  UnstackCpuKernelMod::func_list_ = {UNSTACK_CPU_KERNEL_ATTR(kNumberTypeInt8, int8_t),
                                     UNSTACK_CPU_KERNEL_ATTR(kNumberTypeInt16, int16_t),
                                     UNSTACK_CPU_KERNEL_ATTR(kNumberTypeInt32, int),
                                     UNSTACK_CPU_KERNEL_ATTR(kNumberTypeInt64, int64_t),
                                     UNSTACK_CPU_KERNEL_ATTR(kNumberTypeUInt8, uint8_t),
                                     UNSTACK_CPU_KERNEL_ATTR(kNumberTypeUInt16, uint16_t),
                                     UNSTACK_CPU_KERNEL_ATTR(kNumberTypeUInt32, uint32_t),
                                     UNSTACK_CPU_KERNEL_ATTR(kNumberTypeUInt64, uint64_t),
                                     UNSTACK_CPU_KERNEL_ATTR(kNumberTypeFloat16, float16),
                                     UNSTACK_CPU_KERNEL_ATTR(kNumberTypeFloat32, float),
                                     UNSTACK_CPU_KERNEL_ATTR(kNumberTypeFloat64, double),
                                     UNSTACK_CPU_KERNEL_ATTR(kNumberTypeBool, bool),
                                     UNSTACK_CPU_KERNEL_ATTR(kNumberTypeComplex64, complex64),
                                     UNSTACK_CPU_KERNEL_ATTR(kNumberTypeComplex128, complex128)};

std::vector<KernelAttr> UnstackCpuKernelMod::GetOpSupport() {
  static std::vector<KernelAttr> support_list;
  if (support_list.empty()) {
    (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                         [](const std::tuple<KernelAttr, UnstackFunc, InitIOFunc> &item) { return std::get<0>(item); });
  }

  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, Unstack, UnstackCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
