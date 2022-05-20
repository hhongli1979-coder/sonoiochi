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

#include <algorithm>
#include <functional>
#include <complex>
#include "plugin/device/cpu/kernel/strided_slice_v2_grad_cpu_kernel.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "ir/primitive.h"
#include "nnacl/errorcode.h"

namespace mindspore {
namespace kernel {
namespace {
using complex64 = std::complex<float>;
using complex128 = std::complex<double>;
static size_t CalcIndex(const int *shape, size_t size, int i, size_t pos) {
  size_t res = 1;
  for (size_t j = 0; j < size; j++) {
    res *= shape[(static_cast<size_t>(i) + 1) + j];
  }
  NNACL_CHECK_ZERO_RETURN_ERR(res);
  NNACL_CHECK_ZERO_RETURN_ERR(shape[i]);
  return (pos / res % shape[i]);
}

template <typename T>
int DoStridedSliceV2Grad(const T *inputs, T *output, const int *dx_shape, const StridedSliceParameter *param) {
  if (inputs == NULL || output == NULL || param == NULL) {
    return NNACL_NULL_PTR;
  }
  if (param->num_axes_ > DIMENSION_8D) {
    return NNACL_PARAM_INVALID;
  }

  size_t size = 1;
  const int *s = param->strides_;
  const int *b = param->begins_;
  for (int i = 0; i < DIMENSION_8D; i++) {
    size *= (size_t)(param->in_shape_[i]);
  }

  for (size_t pos = 0; pos < size; pos++) {
    size_t i = CalcIndex(param->in_shape_, 7, 0, pos);
    size_t j = CalcIndex(param->in_shape_, 6, 1, pos);
    size_t k = CalcIndex(param->in_shape_, 5, 2, pos);
    size_t l = CalcIndex(param->in_shape_, 4, 3, pos);
    size_t m = CalcIndex(param->in_shape_, 3, 4, pos);
    size_t n = CalcIndex(param->in_shape_, 2, 5, pos);
    size_t o = CalcIndex(param->in_shape_, 1, 6, pos);
    size_t p = CalcIndex(param->in_shape_, 0, 7, pos);
    size_t input_idx =
      (i * s[0] + b[0]) * dx_shape[1] * dx_shape[2] * dx_shape[3] * dx_shape[4] * dx_shape[5] * dx_shape[6] *
        dx_shape[7] +
      (j * s[1] + b[1]) * dx_shape[2] * dx_shape[3] * dx_shape[4] * dx_shape[5] * dx_shape[6] * dx_shape[7] +
      (k * s[2] + b[2]) * dx_shape[3] * dx_shape[4] * dx_shape[5] * dx_shape[6] * dx_shape[7] +
      (l * s[3] + b[3]) * dx_shape[4] * dx_shape[5] * dx_shape[6] * dx_shape[7] +
      (m * s[4] + b[4]) * dx_shape[5] * dx_shape[6] * dx_shape[7] + (n * s[5] + b[5]) * dx_shape[6] * dx_shape[7] +
      (o * s[6] + b[6]) * dx_shape[7] + (p * s[7] + b[7]);
    output[input_idx] = inputs[pos];
  }
  return NNACL_OK;
}
}  // namespace

void StridedSliceV2GradCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  const size_t dy_index = 4;
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  param_ = (struct StridedSliceParameter *)malloc(sizeof(struct StridedSliceParameter));
  if (param_ == nullptr) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', malloc StridedSliceV2GradParameter failed.";
  }
  output_shape_ = common::AnfAlgo::GetOutputInferShape(kernel_node, 0);
  dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, dy_index);
  std::vector<size_t> input_shape_me = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  (void)std::transform(input_shape_me.begin(), input_shape_me.end(), std::back_inserter(input_shape_),
                       [](const int64_t &value) { return static_cast<int>(value); });
  param_->num_axes_ = input_shape_me.size();
  param_->in_shape_length_ = input_shape_me.size();
  std::vector<int64_t> begin_me = common::AnfAlgo::GetNodeAttr<std::vector<int64_t>>(kernel_node, BEGIN);
  (void)std::transform(begin_me.begin(), begin_me.end(), std::back_inserter(begin_),
                       [](const int64_t &value) { return static_cast<int>(value); });
  auto prim = common::AnfAlgo::GetCNodePrimitive(kernel_node);
  MS_EXCEPTION_IF_NULL(prim);
  auto strides = prim->GetAttr(STRIDES);
  std::vector<int64_t> strides_me = common::AnfAlgo::GetNodeAttr<std::vector<int64_t>>(kernel_node, STRIDES);
  std::vector<int64_t> end_me = common::AnfAlgo::GetNodeAttr<std::vector<int64_t>>(kernel_node, END);
  (void)std::transform(strides_me.begin(), strides_me.end(), std::back_inserter(strides_),
                       [](const int64_t &value) { return static_cast<int>(value); });
  (void)std::transform(end_me.begin(), end_me.end(), std::back_inserter(end_),
                       [](const int64_t &value) { return static_cast<int>(value); });
  if (strides_.size() != end_.size() || strides_.size() != output_shape_.size()) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', the length of 'stride' and 'end' should be equal "
                         "to the dimension of output, but got the length of 'stride': "
                      << strides_.size() << ", the length of 'end': " << end_.size()
                      << ", the dimension of output: " << output_shape_.size();
  }
  ExpandAllMemberDims();
  std::copy(input_shape_.begin(), input_shape_.end(), param_->in_shape_);
  std::copy(begin_.begin(), begin_.end(), param_->begins_);
  std::copy(strides_.begin(), strides_.end(), param_->strides_);
  std::copy(end_.begin(), end_.end(), param_->ends_);
}

void StridedSliceV2GradCpuKernelMod::ExpandAllMemberDims() {
  auto input_len = input_shape_.size();
  if (input_len < DIMENSION_8D) {
    for (size_t i = 0; i < DIMENSION_8D - input_len; ++i) {
      input_shape_.insert(input_shape_.begin(), 1);
    }
  }
  auto output_len = output_shape_.size();
  if (output_len < DIMENSION_8D) {
    for (size_t i = 0; i < DIMENSION_8D - output_len; ++i) {
      output_shape_.insert(output_shape_.begin(), 1);
      begin_.insert(begin_.begin(), 0);
      strides_.insert(strides_.begin(), 1);
      end_.insert(end_.begin(), 1);
    }
  }
  param_->num_axes_ = DIMENSION_8D;
  param_->in_shape_length_ = DIMENSION_8D;

  for (size_t i = 0; i < DIMENSION_8D; ++i) {
    if (begin_[i] < 0) {
      begin_[i] += input_shape_[i];
    }
    if (end_[i] < 0) {
      end_[i] += input_shape_[i];
    }
  }
}

bool StridedSliceV2GradCpuKernelMod::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                            const std::vector<kernel::AddressPtr> & /* workspace */,
                                            const std::vector<kernel::AddressPtr> &outputs) {
  bool ret{true};
  if (dtype_ == kNumberTypeFloat32) {
    ret = LaunchKernel<float>(inputs, outputs);
  } else if (dtype_ == kNumberTypeFloat16) {
    ret = LaunchKernel<float16>(inputs, outputs);
  } else if (dtype_ == kNumberTypeFloat64) {
    ret = LaunchKernel<double>(inputs, outputs);
  } else if (dtype_ == kNumberTypeInt8) {
    ret = LaunchKernel<int8_t>(inputs, outputs);
  } else if (dtype_ == kNumberTypeInt16) {
    ret = LaunchKernel<int16_t>(inputs, outputs);
  } else if (dtype_ == kNumberTypeInt32) {
    ret = LaunchKernel<int32_t>(inputs, outputs);
  } else if (dtype_ == kNumberTypeInt64) {
    ret = LaunchKernel<int64_t>(inputs, outputs);
  } else if (dtype_ == kNumberTypeUInt8) {
    ret = LaunchKernel<uint8_t>(inputs, outputs);
  } else if (dtype_ == kNumberTypeUInt16) {
    ret = LaunchKernel<uint16_t>(inputs, outputs);
  } else if (dtype_ == kNumberTypeUInt32) {
    ret = LaunchKernel<uint32_t>(inputs, outputs);
  } else if (dtype_ == kNumberTypeUInt64) {
    ret = LaunchKernel<uint64_t>(inputs, outputs);
  } else if (dtype_ == kNumberTypeBool) {
    ret = LaunchKernel<bool>(inputs, outputs);
  } else if (dtype_ == kNumberTypeComplex64) {
    ret = LaunchKernel<complex64>(inputs, outputs);
  } else if (dtype_ == kNumberTypeComplex128) {
    ret = LaunchKernel<complex128>(inputs, outputs);
  } else {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the dtype of input should be float32, but got " << dtype_;
    return false;
  }
  return ret;
}

template <typename T>
bool StridedSliceV2GradCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                                  const std::vector<kernel::AddressPtr> &outputs) {
  T *input_addr = reinterpret_cast<T *>(inputs[4]->addr);
  T *output_addr = reinterpret_cast<T *>(outputs[0]->addr);

  auto dx = reinterpret_cast<T *>(output_addr);
  auto dy = reinterpret_cast<T *>(input_addr);

  auto ElementsNum = std::accumulate(output_shape_.begin(), output_shape_.end(), 1LL, std::multiplies<int>());
  std::fill(dx, dx + ElementsNum, static_cast<T>(0.0));
  std::vector<int> output_;
  (void)std::transform(output_shape_.begin(), output_shape_.end(), std::back_inserter(output_),
                       [](const size_t &value) { return static_cast<int>(value); });
  auto ret = DoStridedSliceV2Grad<T>(dy, dx, output_.data(), param_);
  if (ret != EOK) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', raise error, error no: " << ret;
    return false;
  }
  return true;
}

StridedSliceV2GradCpuKernelMod::~StridedSliceV2GradCpuKernelMod() {
  if (param_ != nullptr) {
    free(param_);
    param_ = nullptr;
  }
}

std::vector<KernelAttr> StridedSliceV2GradCpuKernelMod::GetOpSupport() {
  static std::map<std::string, std::vector<KernelAttr>> support_list_map = {
    {kStridedSliceV2Grad,
     {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16),
      KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
      KernelAttr().AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),
      KernelAttr().AddInputAttr(kNumberTypeInt8).AddOutputAttr(kNumberTypeInt8),
      KernelAttr().AddInputAttr(kNumberTypeInt16).AddOutputAttr(kNumberTypeInt16),
      KernelAttr().AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32),
      KernelAttr().AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64),
      KernelAttr().AddInputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeUInt8),
      KernelAttr().AddInputAttr(kNumberTypeUInt16).AddOutputAttr(kNumberTypeUInt16),
      KernelAttr().AddInputAttr(kNumberTypeUInt32).AddOutputAttr(kNumberTypeUInt32),
      KernelAttr().AddInputAttr(kNumberTypeUInt64).AddOutputAttr(kNumberTypeUInt64),
      KernelAttr().AddInputAttr(kNumberTypeBool).AddOutputAttr(kNumberTypeBool),
      KernelAttr().AddInputAttr(kNumberTypeComplex64).AddOutputAttr(kNumberTypeComplex64),
      KernelAttr().AddInputAttr(kNumberTypeComplex128).AddOutputAttr(kNumberTypeComplex128),
      KernelAttr()
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeFloat16)
        .AddOutputAttr(kNumberTypeFloat16),
      KernelAttr()
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeFloat32)
        .AddOutputAttr(kNumberTypeFloat32),
      KernelAttr()
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeFloat64)
        .AddOutputAttr(kNumberTypeFloat64),
      KernelAttr()
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt8)
        .AddOutputAttr(kNumberTypeInt8),
      KernelAttr()
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt16)
        .AddOutputAttr(kNumberTypeInt16),
      KernelAttr()
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddOutputAttr(kNumberTypeInt32),
      KernelAttr()
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt64)
        .AddOutputAttr(kNumberTypeInt64),
      KernelAttr()
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeUInt8)
        .AddOutputAttr(kNumberTypeUInt8),
      KernelAttr()
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeUInt16)
        .AddOutputAttr(kNumberTypeUInt16),
      KernelAttr()
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeUInt32)
        .AddOutputAttr(kNumberTypeUInt32),
      KernelAttr()
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeUInt64)
        .AddOutputAttr(kNumberTypeUInt64),
      KernelAttr()
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeComplex64)
        .AddOutputAttr(kNumberTypeComplex64),
      KernelAttr()
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeComplex128)
        .AddOutputAttr(kNumberTypeComplex128),
      KernelAttr()
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeBool)
        .AddOutputAttr(kNumberTypeBool)}}};

  auto iter = support_list_map.find(kStridedSliceV2Grad);
  return iter->second;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, StridedSliceV2Grad, StridedSliceV2GradCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
