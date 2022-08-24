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

#include "plugin/device/cpu/kernel/pad_v3_cpu_kernel.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr int64_t PADDING_SIZE = 2;
constexpr int kMinDims = 1;
constexpr int kMaxDims = 8;
constexpr size_t kPadV3InputsNum = 2;
constexpr size_t kPadV3InputsNumMax = 3;
constexpr size_t kPadV3OutputsNum = 1;
constexpr int64_t second_last = 2;
const std::vector<std::string> mode_list = {"constant", "reflect", "edge"};
}  // namespace

void PadV3CpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  pad_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 1);
  mode_ = common::AnfAlgo::GetNodeAttr<std::string>(kernel_node, "mode");
  const bool is_mode_available = std::find(mode_list.begin(), mode_list.end(), mode_) != mode_list.end();
  if (is_mode_available == false) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the 'mode' should be 'constant', 'reflect' or 'edge', but got "
                      << mode_;
  }
  paddings_contiguous_ = common::AnfAlgo::GetNodeAttr<bool>(kernel_node, "paddings_contiguous");
  auto input_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
  dims_ = SizeToLong(input_shape.size());
  if (dims_ < kMinDims || dims_ > kMaxDims) {
    MS_LOG(EXCEPTION) << "inputs rank not in [" << kMinDims << ", " << kMaxDims << "]: " << dims_;
  }

  for (int64_t i = 0; i < dims_; ++i) {
    (void)input_shape_.emplace_back(SizeToLong(input_shape[i]));
    input_elements_ *= input_shape_[i];
  }

  auto padding_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 1);
  if (padding_shape.size() != 1) {
    num_paddings_ = 1;
  } else {
    num_paddings_ = SizeToLong(padding_shape[0]);
  }

  auto output_shape = common::AnfAlgo::GetOutputInferShape(kernel_node, 0);
  for (int64_t i = 0; i < dims_; ++i) {
    (void)output_shape_.emplace_back(SizeToLong(output_shape[i]));
    output_elements_ *= output_shape_[i];
  }

  auto kernel_attr = GetKernelAttrFromNode(kernel_node);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(EXCEPTION) << "PadV3 does not support this kernel data type: " << kernel_attr;
  }
  kernel_func_ = func_list_[index].second;
}

template <typename T>
std::vector<std::pair<int64_t, int64_t>> PadV3CpuKernelMod::GetPaddings(const std::vector<AddressPtr> &inputs) {
  auto paddings_arg = reinterpret_cast<T *>(inputs[1]->addr);
  std::vector<std::pair<int64_t, int64_t>> paddings;
  std::vector<int64_t> paddings_tmp;
  if (num_paddings_ == 1) {
    num_paddings_ = (dims_ - second_last) * PADDING_SIZE;
    for (int64_t i = 0; i < num_paddings_; ++i) {
      (void)paddings_tmp.emplace_back(int64_t(*paddings_arg));
    }
  } else {
    for (int64_t i = 0; i < num_paddings_; ++i) {
      (void)paddings_tmp.emplace_back(int64_t(*(paddings_arg + i)));
    }
  }
  if (paddings_contiguous_ == false) {
    std::vector<int64_t> tmp = paddings_tmp;
    for (int64_t i = 0; i < num_paddings_; ++i) {
      if (i % PADDING_SIZE == 0) {
        paddings_tmp[i] = tmp[i / PADDING_SIZE];
      } else {
        paddings_tmp[i] = tmp[(i + num_paddings_) / PADDING_SIZE];
      }
    }
  }
  for (int64_t i = dims_; i > 0; --i) {
    int64_t before, after;
    if (i > SizeToLong(paddings_tmp.size()) / PADDING_SIZE) {
      before = 0;
      after = 0;
    } else {
      before = paddings_tmp[(i - 1) * PADDING_SIZE];
      after = paddings_tmp[i * PADDING_SIZE - 1];
    }
    if (mode_ == "reflect") {
      int64_t output_size = input_shape_[dims_ - i];
      if (before >= output_size || after >= output_size) {
        MS_LOG(EXCEPTION) << "paddings must be less than the input dimension size: " << before << ", " << after
                          << " not less than " << output_size;
      }
      if (before >= output_size + after || after >= output_size + before) {
        MS_LOG(EXCEPTION) << "paddings val invalid";
      }
    }
    (void)paddings.emplace_back(std::make_pair(before, after));
  }
  return paddings;
}

template <typename T>
std::vector<T> PadV3CpuKernelMod::GetIntputsVal(const std::vector<AddressPtr> &inputs,
                                                const std::vector<std::pair<int64_t, int64_t>> &paddings) {
  std::vector<int64_t> input_strides(dims_, 0);
  std::vector<int64_t> offsets(dims_, 0);
  std::vector<int64_t> extents(dims_, 0);
  input_strides[dims_ - 1] = 1;
  input_elements_ = 1;
  for (int64_t i = dims_ - 1; i >= 0; --i) {
    if (i > 0) {
      input_strides[i - 1] = input_strides[i] * input_shape_[i];
    }
    extents[i] = input_shape_[i];
    if (paddings[i].first < 0) {
      extents[i] += paddings[i].first;
      offsets[i] = -paddings[i].first;
    }
    if (paddings[i].second < 0) {
      extents[i] += paddings[i].second;
    }
    input_shape_[i] = extents[i];
    input_elements_ *= input_shape_[i];
  }
  auto inputs_data = reinterpret_cast<T *>(inputs[0]->addr);
  std::vector<T> inputs_addr;
  int64_t new_inx = 0;
  while (new_inx < input_elements_) {
    int64_t temp = new_inx;
    int64_t data_pos = 0;
    for (int64_t i = dims_ - 1; i >= 0; --i) {
      int64_t inx_mod = temp % extents[i];
      temp /= extents[i];
      data_pos += (offsets[i] + inx_mod) * input_strides[i];
    }
    inputs_addr.push_back(*(inputs_data + data_pos));
    ++new_inx;
  }
  return inputs_addr;
}

template <typename T>
void PadV3CpuKernelMod::SolveReflect(const std::vector<int64_t> output_strides, T *outputs_addr,
                                     const std::vector<int64_t> output_pos_in,
                                     std::vector<std::pair<int64_t, int64_t>> paddings) {
  std::vector<int64_t> output_pos_tmp;
  std::vector<int64_t> output_pos;
  for (auto item : output_pos_in) {
    (void)output_pos.emplace_back(item);
  }
  for (int64_t i = dims_ - 1; i >= 0; --i) {
    int64_t count = 0;
    int64_t block_size = output_strides[i];
    int64_t copy_size = block_size * SizeToLong(sizeof(T));
    for (auto item : output_pos) {
      T *output_ptr1 = outputs_addr + item;
      for (int64_t cnt = 1; cnt <= paddings[i].first; ++cnt) {
        (void)memcpy_s(output_ptr1 - cnt * block_size, copy_size, output_ptr1 + cnt * block_size, copy_size);
      }
      T *output_ptr2 = outputs_addr + item + input_shape_[i] * block_size;
      for (int64_t cnt = 1; cnt <= paddings[i].second; ++cnt) {
        (void)memcpy_s(output_ptr2 + (cnt - 1) * block_size, copy_size, output_ptr2 - (cnt + 1) * block_size,
                       copy_size);
      }
      if (i > 0 && count % input_shape_[i - 1] == 0) {
        (void)output_pos_tmp.emplace_back(item - paddings[i].first * block_size);
      }
      ++count;
    }
    output_pos.clear();
    for (auto item : output_pos_tmp) {
      (void)output_pos.emplace_back(item);
    }
    output_pos_tmp.clear();
  }
}

template <typename T>
void PadV3CpuKernelMod::SolveEdge(const std::vector<int64_t> output_strides, T *outputs_addr,
                                  const std::vector<int64_t> output_pos_in,
                                  std::vector<std::pair<int64_t, int64_t>> paddings) {
  std::vector<int64_t> output_pos_tmp;
  std::vector<int64_t> output_pos;
  for (auto item : output_pos_in) {
    (void)output_pos.emplace_back(item);
  }
  for (int64_t i = dims_ - 1; i >= 0; --i) {
    int64_t count = 0;
    int64_t block_size = output_strides[i];
    int64_t copy_size = block_size * SizeToLong(sizeof(T));
    for (auto item : output_pos) {
      T *output_ptr1 = outputs_addr + item;
      for (int64_t cnt = 1; cnt <= paddings[i].first; ++cnt) {
        (void)memcpy_s(output_ptr1 - cnt * block_size, copy_size, output_ptr1, copy_size);
      }
      T *output_ptr2 = outputs_addr + item + input_shape_[i] * block_size;
      for (int64_t cnt = 1; cnt <= paddings[i].second; ++cnt) {
        (void)memcpy_s(output_ptr2 + (cnt - 1) * block_size, copy_size, output_ptr2 - block_size, copy_size);
      }
      if (i > 0 && count % input_shape_[i - 1] == 0) {
        (void)output_pos_tmp.emplace_back(item - paddings[i].first * block_size);
      }
      ++count;
    }
    output_pos.clear();
    for (auto item : output_pos_tmp) {
      (void)output_pos.emplace_back(item);
    }
    output_pos_tmp.clear();
  }
}

template <typename T>
std::vector<int64_t> PadV3CpuKernelMod::GetOutputPos(const std::vector<std::pair<int64_t, int64_t>> index,
                                                     T *outputs_addr, const std::vector<T> inputs_addr) {
  std::vector<int64_t> pos(dims_ - 1, 0);
  std::vector<int64_t> output_pos;
  int64_t output_index = index[0].first;
  int64_t inx = 0;
  while (inx < input_elements_) {
    for (int64_t i = 0; i < input_shape_[dims_ - 1]; ++i) {
      *(outputs_addr + output_index + i) = inputs_addr[inx + i];
    }
    if (mode_ == "reflect" || mode_ == "edge") {
      (void)output_pos.emplace_back(output_index);
    }
    pos[dims_ - second_last] += 1;
    int64_t dep = dims_ - 1;
    for (int64_t i = dims_ - 2; i >= 0; --i) {
      if (i > 0 && pos[i] >= input_shape_[i]) {
        pos[i] -= input_shape_[i];
        pos[i - 1] += 1;
        dep = i;
      } else {
        break;
      }
    }
    output_index += index[dep].first + index[dep].second + input_shape_[dims_ - 1];
    inx += input_shape_[dims_ - 1];
  }
  return output_pos;
}

template <typename T, typename S>
bool PadV3CpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
                                     const std::vector<AddressPtr> &outputs) {
  if (mode_ == "constant" || inputs.size() == kPadV3InputsNumMax) {
    CHECK_KERNEL_INPUTS_NUM(inputs.size(), kPadV3InputsNumMax, kernel_name_);
  } else {
    CHECK_KERNEL_INPUTS_NUM(inputs.size(), kPadV3InputsNum, kernel_name_);
  }
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kPadV3OutputsNum, kernel_name_);
  if (output_elements_ == 0) {
    return true;
  }
  std::vector<std::pair<int64_t, int64_t>> paddings = GetPaddings<S>(inputs);
  std::vector<T> inputs_addr = GetIntputsVal<T>(inputs, paddings);
  for (int64_t i = dims_ - 1; i >= 0; --i) {
    if (paddings[i].first < 0) {
      paddings[i].first = 0;
    }
    if (paddings[i].second < 0) {
      paddings[i].second = 0;
    }
  }
  std::vector<int64_t> output_strides(dims_, 0);
  std::vector<std::pair<int64_t, int64_t>> index(dims_);
  output_strides[dims_ - 1] = 1;
  for (int64_t i = dims_ - 1; i > 0; --i) {
    output_strides[i - 1] = output_strides[i] * output_shape_[i];
  }
  index[dims_ - 1] = std::make_pair(output_strides[dims_ - 1] * paddings[dims_ - 1].first,
                                    output_strides[dims_ - 1] * paddings[dims_ - 1].second);
  for (int64_t i = dims_ - 1; i > 0; --i) {
    index[i - 1].first = index[i].first + output_strides[i - 1] * paddings[i - 1].first;
    index[i - 1].second = index[i].second + output_strides[i - 1] * paddings[i - 1].second;
  }
  auto outputs_addr = reinterpret_cast<T *>(outputs[0]->addr);
  if (mode_ == "constant") {
    T constant_value = *(reinterpret_cast<T *>(inputs[2]->addr));
    for (int64_t i = 0; i < output_elements_; ++i) {
      *(outputs_addr + i) = constant_value;
    }
    if (dims_ == 1) {
      for (int64_t i = 0; i < input_elements_; ++i) {
        *(outputs_addr + paddings[0].first + i) = inputs_addr[i];
      }
      return true;
    }
  }
  std::vector<int64_t> output_pos = GetOutputPos(index, outputs_addr, inputs_addr);
  if (mode_ == "reflect") {
    SolveReflect<T>(output_strides, outputs_addr, output_pos, paddings);
  } else if (mode_ == "edge") {
    SolveEdge<T>(output_strides, outputs_addr, output_pos, paddings);
  }
  return true;
}

std::vector<std::pair<KernelAttr, PadV3CpuKernelMod::SelectFunc>> PadV3CpuKernelMod::func_list_ = {
  {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeFloat16),
   &PadV3CpuKernelMod::LaunchKernel<float16, int64_t>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeFloat32),
   &PadV3CpuKernelMod::LaunchKernel<float, int64_t>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeFloat64),
   &PadV3CpuKernelMod::LaunchKernel<double, int64_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt8).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt8),
   &PadV3CpuKernelMod::LaunchKernel<int8_t, int64_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt16).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt16),
   &PadV3CpuKernelMod::LaunchKernel<int16_t, int64_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt32),
   &PadV3CpuKernelMod::LaunchKernel<int32_t, int64_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64),
   &PadV3CpuKernelMod::LaunchKernel<int64_t, int64_t>},
  {KernelAttr().AddInputAttr(kNumberTypeUInt8).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeUInt8),
   &PadV3CpuKernelMod::LaunchKernel<uint8_t, int64_t>},
  {KernelAttr().AddInputAttr(kNumberTypeUInt16).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeUInt16),
   &PadV3CpuKernelMod::LaunchKernel<uint16_t, int64_t>},
  {KernelAttr().AddInputAttr(kNumberTypeUInt32).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeUInt32),
   &PadV3CpuKernelMod::LaunchKernel<uint32_t, int64_t>},
  {KernelAttr().AddInputAttr(kNumberTypeUInt64).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeUInt64),
   &PadV3CpuKernelMod::LaunchKernel<uint64_t, int64_t>},
  {KernelAttr().AddInputAttr(kNumberTypeComplex64).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeComplex64),
   &PadV3CpuKernelMod::LaunchKernel<std::complex<float>, int64_t>},
  {KernelAttr().AddInputAttr(kNumberTypeComplex128).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeComplex128),
   &PadV3CpuKernelMod::LaunchKernel<std::complex<double>, int64_t>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat16),
   &PadV3CpuKernelMod::LaunchKernel<float16, int32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat32),
   &PadV3CpuKernelMod::LaunchKernel<float, int32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat64),
   &PadV3CpuKernelMod::LaunchKernel<double, int32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt8).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt8),
   &PadV3CpuKernelMod::LaunchKernel<int8_t, int32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt16).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt16),
   &PadV3CpuKernelMod::LaunchKernel<int16_t, int32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32),
   &PadV3CpuKernelMod::LaunchKernel<int32_t, int32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt64),
   &PadV3CpuKernelMod::LaunchKernel<int64_t, int32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeUInt8).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeUInt8),
   &PadV3CpuKernelMod::LaunchKernel<uint8_t, int32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeUInt16).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeUInt16),
   &PadV3CpuKernelMod::LaunchKernel<uint16_t, int32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeUInt32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeUInt32),
   &PadV3CpuKernelMod::LaunchKernel<uint32_t, int32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeUInt64).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeUInt64),
   &PadV3CpuKernelMod::LaunchKernel<uint64_t, int32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeComplex64).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeComplex64),
   &PadV3CpuKernelMod::LaunchKernel<std::complex<float>, int32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeComplex128).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeComplex128),
   &PadV3CpuKernelMod::LaunchKernel<std::complex<double>, int32_t>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeFloat16)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeFloat16)
     .AddOutputAttr(kNumberTypeFloat16),
   &PadV3CpuKernelMod::LaunchKernel<float16, int64_t>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeFloat32)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeFloat32)
     .AddOutputAttr(kNumberTypeFloat32),
   &PadV3CpuKernelMod::LaunchKernel<float, int64_t>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeFloat64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeFloat64)
     .AddOutputAttr(kNumberTypeFloat64),
   &PadV3CpuKernelMod::LaunchKernel<double, int64_t>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeInt8)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt8)
     .AddOutputAttr(kNumberTypeInt8),
   &PadV3CpuKernelMod::LaunchKernel<int8_t, int64_t>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeInt16)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt16)
     .AddOutputAttr(kNumberTypeInt16),
   &PadV3CpuKernelMod::LaunchKernel<int16_t, int64_t>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeInt32)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt32)
     .AddOutputAttr(kNumberTypeInt32),
   &PadV3CpuKernelMod::LaunchKernel<int32_t, int64_t>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeInt64),
   &PadV3CpuKernelMod::LaunchKernel<int64_t, int64_t>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeUInt8)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeUInt8)
     .AddOutputAttr(kNumberTypeUInt8),
   &PadV3CpuKernelMod::LaunchKernel<uint8_t, int64_t>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeUInt16)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeUInt16)
     .AddOutputAttr(kNumberTypeUInt16),
   &PadV3CpuKernelMod::LaunchKernel<uint16_t, int64_t>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeUInt32)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeUInt32)
     .AddOutputAttr(kNumberTypeUInt32),
   &PadV3CpuKernelMod::LaunchKernel<uint32_t, int64_t>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeUInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeUInt64)
     .AddOutputAttr(kNumberTypeUInt64),
   &PadV3CpuKernelMod::LaunchKernel<uint64_t, int64_t>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeComplex64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeComplex64)
     .AddOutputAttr(kNumberTypeComplex64),
   &PadV3CpuKernelMod::LaunchKernel<std::complex<float>, int64_t>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeComplex128)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeComplex128)
     .AddOutputAttr(kNumberTypeComplex128),
   &PadV3CpuKernelMod::LaunchKernel<std::complex<double>, int64_t>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeFloat16)
     .AddInputAttr(kNumberTypeInt32)
     .AddInputAttr(kNumberTypeFloat16)
     .AddOutputAttr(kNumberTypeFloat16),
   &PadV3CpuKernelMod::LaunchKernel<float16, int32_t>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeFloat32)
     .AddInputAttr(kNumberTypeInt32)
     .AddInputAttr(kNumberTypeFloat32)
     .AddOutputAttr(kNumberTypeFloat32),
   &PadV3CpuKernelMod::LaunchKernel<float, int32_t>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeFloat64)
     .AddInputAttr(kNumberTypeInt32)
     .AddInputAttr(kNumberTypeFloat64)
     .AddOutputAttr(kNumberTypeFloat64),
   &PadV3CpuKernelMod::LaunchKernel<double, int32_t>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeInt8)
     .AddInputAttr(kNumberTypeInt32)
     .AddInputAttr(kNumberTypeInt8)
     .AddOutputAttr(kNumberTypeInt8),
   &PadV3CpuKernelMod::LaunchKernel<int8_t, int32_t>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeInt16)
     .AddInputAttr(kNumberTypeInt32)
     .AddInputAttr(kNumberTypeInt16)
     .AddOutputAttr(kNumberTypeInt16),
   &PadV3CpuKernelMod::LaunchKernel<int16_t, int32_t>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeInt32)
     .AddInputAttr(kNumberTypeInt32)
     .AddInputAttr(kNumberTypeInt32)
     .AddOutputAttr(kNumberTypeInt32),
   &PadV3CpuKernelMod::LaunchKernel<int32_t, int32_t>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt32)
     .AddInputAttr(kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeInt64),
   &PadV3CpuKernelMod::LaunchKernel<int64_t, int32_t>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeUInt8)
     .AddInputAttr(kNumberTypeInt32)
     .AddInputAttr(kNumberTypeUInt8)
     .AddOutputAttr(kNumberTypeUInt8),
   &PadV3CpuKernelMod::LaunchKernel<uint8_t, int32_t>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeUInt16)
     .AddInputAttr(kNumberTypeInt32)
     .AddInputAttr(kNumberTypeUInt16)
     .AddOutputAttr(kNumberTypeUInt16),
   &PadV3CpuKernelMod::LaunchKernel<uint16_t, int32_t>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeUInt32)
     .AddInputAttr(kNumberTypeInt32)
     .AddInputAttr(kNumberTypeUInt32)
     .AddOutputAttr(kNumberTypeUInt32),
   &PadV3CpuKernelMod::LaunchKernel<uint32_t, int32_t>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeUInt64)
     .AddInputAttr(kNumberTypeInt32)
     .AddInputAttr(kNumberTypeUInt64)
     .AddOutputAttr(kNumberTypeUInt64),
   &PadV3CpuKernelMod::LaunchKernel<uint64_t, int32_t>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeComplex64)
     .AddInputAttr(kNumberTypeInt32)
     .AddInputAttr(kNumberTypeComplex64)
     .AddOutputAttr(kNumberTypeComplex64),
   &PadV3CpuKernelMod::LaunchKernel<std::complex<float>, int32_t>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeComplex128)
     .AddInputAttr(kNumberTypeInt32)
     .AddInputAttr(kNumberTypeComplex128)
     .AddOutputAttr(kNumberTypeComplex128),
   &PadV3CpuKernelMod::LaunchKernel<std::complex<double>, int32_t>}};

std::vector<KernelAttr> PadV3CpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, SelectFunc> &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, PadV3, PadV3CpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
