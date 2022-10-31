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
#include "plugin/device/cpu/kernel/mode_cpu_kernel.h"

#include <cmath>
#include <functional>
#include <type_traits>
#include <algorithm>
#include <vector>

#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "plugin/device/cpu/kernel/arithmetic_cpu_kernel.h"
#include "plugin/device/cpu/kernel/cpu_kernel.h"

namespace {
const size_t kDataSizeThreshold = 4 * 1024;
const size_t kNumber0 = 0;
const size_t kNumber1 = 1;
const size_t kNumber3 = 3;

#define MODE_COMPUTE_CASE(DTYPE, TYPE)         \
  case (DTYPE): {                              \
    ret = LaunchKernel<TYPE>(inputs, outputs); \
    break;                                     \
  }
}  // namespace

namespace mindspore {
namespace kernel {
void ModeCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  input_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  output1_shape_ = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
  output2_shape_ = AnfAlgo::GetOutputDeviceShape(kernel_node, 1);
  input_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  dim_ = common::AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "dim");
  keepdim_ = common::AnfAlgo::GetNodeAttr<bool>(kernel_node, "keepdim");
  auto input_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  int64_t dims = static_cast<int64_t>(input_shape.size());
  int64_t dim_tmp = dim_;
  if (dim_ < 0) {
    dim_tmp += dims;
  }
  if (dim_tmp < 0 || dim_tmp >= dims) {
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << ",The size of input dim must between" << (dims * (-1))
                             << "and" << (dims - 1) << " but got" << (dim_);
  } else {
    dim_ = dim_tmp;
  }
}

bool ModeCpuKernelMod::Launch(const std::vector<kernel::AddressPtr> &inputs, const std::vector<kernel::AddressPtr> &,
                              const std::vector<kernel::AddressPtr> &outputs) {
  bool ret = true;
  switch (input_dtype_) {
    MODE_COMPUTE_CASE(kNumberTypeInt8, int8_t)
    MODE_COMPUTE_CASE(kNumberTypeInt16, int16_t)
    MODE_COMPUTE_CASE(kNumberTypeInt32, int32_t)
    MODE_COMPUTE_CASE(kNumberTypeInt64, int64_t)
    MODE_COMPUTE_CASE(kNumberTypeUInt8, uint8_t)
    MODE_COMPUTE_CASE(kNumberTypeFloat16, float16)
    MODE_COMPUTE_CASE(kNumberTypeFloat32, float)
    MODE_COMPUTE_CASE(kNumberTypeFloat64, double)
    default:
      ret = false;
      MS_EXCEPTION(TypeError) << "For '" << kernel_name_ << ",Unsupported input data type: " << input_dtype_;
  }
  return ret;
}

template <typename T>
T ModeCpuKernelMod::DoMode1(std::vector<T> c_value) {
  sort(c_value.begin(), c_value.end());
  int64_t maxtime_tmp = 0;
  int64_t maxtime = 0;
  T maxvalue = c_value[0];
  for (int64_t i = c_value.size() - 1; i >= 1; i--) {
    if (c_value[i] == c_value[i - 1]) {
      maxtime_tmp++;
      if (maxtime_tmp >= maxtime) {
        maxtime = maxtime_tmp;
        maxvalue = c_value[i];
      }
    } else {
      maxtime_tmp = 0;
    }
  }
  return maxvalue;
}

template <typename T>
int64_t ModeCpuKernelMod::DoMode2(std::vector<T> c_index, T aim) {
  int64_t pos = 0;
  for (int64_t i = c_index.size() - 1; i >= 0; i--) {
    if (c_index[i] == aim) {
      pos = i;
      break;
    }
  }
  return static_cast<int64_t>(pos);
}

template <typename T>
bool ModeCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                    const std::vector<kernel::AddressPtr> &outputs) {
  auto input_data_addr = reinterpret_cast<T *>(inputs[0]->addr);
  auto output1_data_addr = reinterpret_cast<T *>(outputs[0]->addr);
  auto output2_data_addr = reinterpret_cast<int64_t *>(outputs[1]->addr);
  std::vector<int64_t> tensor_sizes = input_shape_;
  tensor_sizes.push_back(1);
  int64_t count = 1;
  for (size_t i = 0; i < input_shape_.size(); i++) {
    count = count * input_shape_[i];
  }
  const int N = count + 1;
  T b[N];
  int64_t step = 1;
  int64_t lenofsize = static_cast<int64_t>(tensor_sizes.size());
  int64_t dim = static_cast<int64_t>(dim_);
  for (int64_t i = lenofsize - 1; i > dim; i--) {
    step *= tensor_sizes[i];
  }
  if (step == 0) {
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_
                             << ",The size of input dims is illegal for existing dim is zero.";
  }
  for (int64_t i = 0; i < count; ++i) {
    *(b + i) = *(input_data_addr + i);
  }
  int64_t smallcount = input_shape_[dim];
  if (smallcount == 0) {
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << ",The size of input dim is illegal for target dim is zero.";
  }
  int64_t bigcount = 1;
  if (smallcount > 0) {
    bigcount = (count) / (smallcount);
  }
  std::vector<T> d;
  std::vector<int64_t> idx;
  int64_t indextmp = 0;
  for (int64_t i = 0; i < bigcount; i++) {
    std::vector<T> c;
    if (i % step != 0)
      indextmp++;
    else
      indextmp = i * smallcount;
    for (int64_t j = 0; j < smallcount; j++) {
      c.push_back(b[indextmp + j * step]);
    }
    T value_temp = DoMode1<T>(c);
    int64_t index_temp = DoMode2<T>(c, value_temp);
    d.push_back(value_temp);
    idx.push_back(index_temp);
    c.clear();
  }
  size_t dsize = static_cast<size_t>(d.size());
  for (size_t i = 0; i < dsize; ++i) {
    output1_data_addr[i] = d[i];
    output2_data_addr[i] = idx[i];
  }
  return true;
}

std::vector<KernelAttr> ModeCpuKernelMod::GetOpSupport() {
  static std::vector<KernelAttr> support_list = {
    KernelAttr().AddInputAttr(kNumberTypeInt8).AddOutputAttr(kNumberTypeInt8).AddOutputAttr(kNumberTypeInt64),
    KernelAttr().AddInputAttr(kNumberTypeInt16).AddOutputAttr(kNumberTypeInt16).AddOutputAttr(kNumberTypeInt64),
    KernelAttr().AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt64),
    KernelAttr().AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64),
    KernelAttr().AddInputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeInt64),
    KernelAttr().AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeInt64),
    KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeInt64),
    KernelAttr().AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeInt64),
  };
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, Mode, ModeCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
