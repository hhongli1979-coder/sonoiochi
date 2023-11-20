/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/cpu/kernel/sequence/sequence_slice_cpu_kernel.h"
#include <algorithm>
#include <complex>
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "include/common/thread_pool.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kSequenceSliceInputNum = 4;
constexpr size_t kSequenceSliceOutputNum = 1;
}  // namespace

bool SequenceSliceCpuKernelMod::Init(const std::vector<KernelTensor *> &inputs,
                                     const std::vector<KernelTensor *> &outputs) {
  MS_LOG(ERROR) << "==========";
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it does not support this kernel data type: " << kernel_attr;
    return false;
  }
  kernel_func_ = func_list_[index].second;
  MS_LOG(ERROR) << "==========";
  return true;
}

int SequenceSliceCpuKernelMod::Resize(const std::vector<KernelTensor *> &inputs,
                                      const std::vector<KernelTensor *> &outputs) {
  MS_LOG(ERROR) << "==========";
  int ret = KernelMod::Resize(inputs, outputs);
  if (ret != 0) {
    return ret;
  }
  MS_LOG(ERROR) << "==========";
  return KRET_OK;
}

int64_t SliceGetStartPoint(int64_t start, int64_t len, int64_t step) {
  if (step > 0) {
    if (start <= -len) {
      start = 0;
    } else if (start < 0) {
      start += len;
    }
  } else {
    if (start >= len) {
      start = -1;
    } else if (start >= 0 && start < len) {
      start -= len;
    }
  }
  return start;
}

int64_t SliceGetEndPoint(int64_t end, int64_t len, int64_t step) {
  if (step > 0) {
    if (end > len) {
      end = len;
    } else if (end > -len && end < 0) {
      end += len;
    }
  } else {
    if (end < -len) {
      end = -1 - len;
    } else if (end >= 0 && end < len) {
      end -= len;
    }
  }
  return end;
}

template <typename T, typename D0, typename D1, typename D2>
bool SequenceSliceCpuKernelMod::LaunchKernel(const std::vector<KernelTensor *> &inputs,
                                             const std::vector<KernelTensor *> &,
                                             const std::vector<KernelTensor *> &outputs) {
  const auto seq_addr = GetDeviceAddress<T>(inputs, 0);
  const auto start_addr = GetDeviceAddress<D0>(inputs, 1);
  const auto stop_addr = GetDeviceAddress<D1>(inputs, 2);
  const auto step_addr = GetDeviceAddress<D2>(inputs, 3);
  auto output_addr = GetDeviceAddress<T>(outputs, 0);
  int64_t data_len = static_cast<int64_t>(inputs[0]->size() / sizeof(T));
  auto len = SizeToLong(inputs[0]->GetType()->cast<TuplePtr>()->size());


  for (size_t i = 0; i < LongToSize(len); ++i) {
    MS_LOG(ERROR) << "==========input: [" << i << "]" << seq_addr[i];
  }
  int64_t orig_start = start_addr[0];
  int64_t orig_stop = stop_addr[0];
  int64_t step = step_addr[0];
  MS_LOG(ERROR) << "==========len: " << len;
  MS_LOG(ERROR) << "==========origi_start: " << orig_start;
  MS_LOG(ERROR) << "==========origi_stop: " << orig_stop;
  MS_LOG(ERROR) << "==========step: " << step;

  int64_t start = SliceGetStartPoint(orig_start, len, step);
  int64_t stop = SliceGetEndPoint(orig_stop, len, step);

  if (step > 0) {
    if (start >= stop) {
      return true;
    }
  } else if (step < 0) {
    if (start <= stop) {
      return true;
    }
  } else {
    MS_EXCEPTION(ValueError) << "For 'SequenceSlice', step cannot be 0.";
  }
  int64_t tensor_length = static_cast<int64_t>(data_len / len);
  MS_LOG(ERROR) << "==========data_len: " << data_len;
  MS_LOG(ERROR) << "==========len: " << len;
  MS_LOG(ERROR) << "==========tensor_length: " << tensor_length;
  MS_LOG(ERROR) << "==========step: " << step;
  MS_LOG(ERROR) << "==========start: " << start;
  MS_LOG(ERROR) << "==========stop: " << stop;
  MS_LOG(ERROR) << "==========step: " << step;
  
  if (step > 0) {
    int64_t idx = 0;
    for (int64_t i = start; i < stop; i += step) {
      for (int64_t j = 0; j < tensor_length; j++) {
        output_addr[idx] = seq_addr[j + i * tensor_length];
        idx++;
      }
    }
    for (int64_t k = 0; k < idx; ++k) {
      MS_LOG(ERROR) << "==========output_addr: [" << k << "]" << output_addr[k];
    }
    return true;
  } else {
    int64_t idx = 0;
    for (int64_t i = start; i > stop; i += step) {
      for (int64_t j = 0; j < tensor_length; j++) {
        output_addr[idx] = seq_addr[j + i * tensor_length + data_len];
        idx++;
      }
    }
    for (int64_t k = 0; k < idx; ++k) {
      MS_LOG(ERROR) << "==========output_addr1: [" << k << "]" << output_addr[k];
    }
    return true;
  }

  // return false;
}

bool SequenceSliceCpuKernelMod::Launch(const std::vector<KernelTensor *> &inputs,
                                       const std::vector<KernelTensor *> &workspace,
                                       const std::vector<KernelTensor *> &outputs) {
  MS_LOG(ERROR) << "==========";
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kSequenceSliceInputNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kSequenceSliceOutputNum, kernel_name_);
  MS_LOG(ERROR) << "==========";
  return kernel_func_(this, inputs, workspace, outputs);
}

std::vector<std::pair<KernelAttr, SequenceSliceCpuKernelMod::SequenceSliceFunc>> SequenceSliceCpuKernelMod::func_list_ =
  {{KernelAttr()
      .AddInputAttr(kObjectTypeTuple, kNumberTypeFloat32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddOutputAttr(kObjectTypeTuple, kNumberTypeFloat32),
    &SequenceSliceCpuKernelMod::LaunchKernel<float, int, int, int>},
   {KernelAttr()
      .AddInputAttr(kObjectTypeTuple, kNumberTypeFloat32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddOutputAttr(kObjectTypeTuple, kNumberTypeFloat32),
    &SequenceSliceCpuKernelMod::LaunchKernel<float, int, int, int64_t>},
   {KernelAttr()
      .AddInputAttr(kObjectTypeTuple, kNumberTypeFloat32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddOutputAttr(kObjectTypeTuple, kNumberTypeFloat32),
    &SequenceSliceCpuKernelMod::LaunchKernel<float, int, int64_t, int>},
   {KernelAttr()
      .AddInputAttr(kObjectTypeTuple, kNumberTypeFloat32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddOutputAttr(kObjectTypeTuple, kNumberTypeFloat32),
    &SequenceSliceCpuKernelMod::LaunchKernel<float, int, int64_t, int64_t>},
   {KernelAttr()
      .AddInputAttr(kObjectTypeTuple, kNumberTypeFloat32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddOutputAttr(kObjectTypeTuple, kNumberTypeFloat32),
    &SequenceSliceCpuKernelMod::LaunchKernel<float, int64_t, int, int>},
   {KernelAttr()
      .AddInputAttr(kObjectTypeTuple, kNumberTypeFloat32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddOutputAttr(kObjectTypeTuple, kNumberTypeFloat32),
    &SequenceSliceCpuKernelMod::LaunchKernel<float, int64_t, int, int64_t>},
   {KernelAttr()
      .AddInputAttr(kObjectTypeTuple, kNumberTypeFloat32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddOutputAttr(kObjectTypeTuple, kNumberTypeFloat32),
    &SequenceSliceCpuKernelMod::LaunchKernel<float, int64_t, int64_t, int>},
   {KernelAttr()
      .AddInputAttr(kObjectTypeTuple, kNumberTypeFloat32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddOutputAttr(kObjectTypeTuple, kNumberTypeFloat32),
    &SequenceSliceCpuKernelMod::LaunchKernel<float, int64_t, int64_t, int64_t>},
   {KernelAttr()
      .AddInputAttr(kObjectTypeTuple, kNumberTypeDouble)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddOutputAttr(kObjectTypeTuple, kNumberTypeDouble),
    &SequenceSliceCpuKernelMod::LaunchKernel<double, int, int, int>},
   {KernelAttr()
      .AddInputAttr(kObjectTypeTuple, kNumberTypeDouble)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddOutputAttr(kObjectTypeTuple, kNumberTypeDouble),
    &SequenceSliceCpuKernelMod::LaunchKernel<double, int, int, int64_t>},
   {KernelAttr()
      .AddInputAttr(kObjectTypeTuple, kNumberTypeDouble)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddOutputAttr(kObjectTypeTuple, kNumberTypeDouble),
    &SequenceSliceCpuKernelMod::LaunchKernel<double, int, int64_t, int>},
   {KernelAttr()
      .AddInputAttr(kObjectTypeTuple, kNumberTypeDouble)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddOutputAttr(kObjectTypeTuple, kNumberTypeDouble),
    &SequenceSliceCpuKernelMod::LaunchKernel<double, int, int64_t, int64_t>},
   {KernelAttr()
      .AddInputAttr(kObjectTypeTuple, kNumberTypeDouble)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddOutputAttr(kObjectTypeTuple, kNumberTypeDouble),
    &SequenceSliceCpuKernelMod::LaunchKernel<double, int64_t, int, int>},
   {KernelAttr()
      .AddInputAttr(kObjectTypeTuple, kNumberTypeDouble)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddOutputAttr(kObjectTypeTuple, kNumberTypeDouble),
    &SequenceSliceCpuKernelMod::LaunchKernel<double, int64_t, int, int64_t>},
   {KernelAttr()
      .AddInputAttr(kObjectTypeTuple, kNumberTypeDouble)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddOutputAttr(kObjectTypeTuple, kNumberTypeDouble),
    &SequenceSliceCpuKernelMod::LaunchKernel<double, int64_t, int64_t, int>},
   {KernelAttr()
      .AddInputAttr(kObjectTypeTuple, kNumberTypeDouble)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddOutputAttr(kObjectTypeTuple, kNumberTypeDouble),
    &SequenceSliceCpuKernelMod::LaunchKernel<double, int64_t, int64_t, int64_t>},
   {KernelAttr()
      .AddInputAttr(kObjectTypeTuple, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddOutputAttr(kObjectTypeTuple, kNumberTypeInt32),
    &SequenceSliceCpuKernelMod::LaunchKernel<int, int, int, int>},
   {KernelAttr()
      .AddInputAttr(kObjectTypeTuple, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddOutputAttr(kObjectTypeTuple, kNumberTypeInt32),
    &SequenceSliceCpuKernelMod::LaunchKernel<int, int, int, int64_t>},
   {KernelAttr()
      .AddInputAttr(kObjectTypeTuple, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddOutputAttr(kObjectTypeTuple, kNumberTypeInt32),
    &SequenceSliceCpuKernelMod::LaunchKernel<int, int, int64_t, int>},
   {KernelAttr()
      .AddInputAttr(kObjectTypeTuple, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddOutputAttr(kObjectTypeTuple, kNumberTypeInt32),
    &SequenceSliceCpuKernelMod::LaunchKernel<int, int, int64_t, int64_t>},
   {KernelAttr()
      .AddInputAttr(kObjectTypeTuple, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddOutputAttr(kObjectTypeTuple, kNumberTypeInt32),
    &SequenceSliceCpuKernelMod::LaunchKernel<int, int64_t, int, int>},
   {KernelAttr()
      .AddInputAttr(kObjectTypeTuple, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddOutputAttr(kObjectTypeTuple, kNumberTypeInt32),
    &SequenceSliceCpuKernelMod::LaunchKernel<int, int64_t, int, int64_t>},
   {KernelAttr()
      .AddInputAttr(kObjectTypeTuple, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddOutputAttr(kObjectTypeTuple, kNumberTypeInt32),
    &SequenceSliceCpuKernelMod::LaunchKernel<int, int64_t, int64_t, int>},
   {KernelAttr()
      .AddInputAttr(kObjectTypeTuple, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddOutputAttr(kObjectTypeTuple, kNumberTypeInt32),
    &SequenceSliceCpuKernelMod::LaunchKernel<int, int64_t, int64_t, int64_t>},
   {KernelAttr()
      .AddInputAttr(kObjectTypeTuple, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddOutputAttr(kObjectTypeTuple, kNumberTypeInt64),
    &SequenceSliceCpuKernelMod::LaunchKernel<int64_t, int, int, int>},
   {KernelAttr()
      .AddInputAttr(kObjectTypeTuple, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddOutputAttr(kObjectTypeTuple, kNumberTypeInt64),
    &SequenceSliceCpuKernelMod::LaunchKernel<int64_t, int, int, int64_t>},
   {KernelAttr()
      .AddInputAttr(kObjectTypeTuple, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddOutputAttr(kObjectTypeTuple, kNumberTypeInt64),
    &SequenceSliceCpuKernelMod::LaunchKernel<int64_t, int, int64_t, int>},
   {KernelAttr()
      .AddInputAttr(kObjectTypeTuple, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddOutputAttr(kObjectTypeTuple, kNumberTypeInt64),
    &SequenceSliceCpuKernelMod::LaunchKernel<int64_t, int, int64_t, int64_t>},
   {KernelAttr()
      .AddInputAttr(kObjectTypeTuple, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddOutputAttr(kObjectTypeTuple, kNumberTypeInt64),
    &SequenceSliceCpuKernelMod::LaunchKernel<int64_t, int64_t, int, int>},
   {KernelAttr()
      .AddInputAttr(kObjectTypeTuple, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddOutputAttr(kObjectTypeTuple, kNumberTypeInt64),
    &SequenceSliceCpuKernelMod::LaunchKernel<int64_t, int64_t, int, int64_t>},
   {KernelAttr()
      .AddInputAttr(kObjectTypeTuple, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt32)
      .AddOutputAttr(kObjectTypeTuple, kNumberTypeInt64),
    &SequenceSliceCpuKernelMod::LaunchKernel<int64_t, int64_t, int64_t, int>},
   {KernelAttr()
      .AddInputAttr(kObjectTypeTuple, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
      .AddOutputAttr(kObjectTypeTuple, kNumberTypeInt64),
    &SequenceSliceCpuKernelMod::LaunchKernel<int64_t, int64_t, int64_t, int64_t>}};

std::vector<KernelAttr> SequenceSliceCpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, SequenceSliceFunc> &item) { return item.first; });
  return support_list;
}
MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, SequenceSlice, SequenceSliceCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
