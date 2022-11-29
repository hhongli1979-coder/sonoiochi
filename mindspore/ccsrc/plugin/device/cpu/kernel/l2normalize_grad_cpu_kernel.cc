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

#include "plugin/device/cpu/kernel/l2normalize_grad_cpu_kernel.h"
#include <algorithm>
#include <complex>
#include <string>
#include <memory>
#include <utility>
#include "mindspore/core/ops/grad/l2_normalize_grad.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kL2NormalizeGradInputsNum = 3;
constexpr size_t kL2NormalizeGradOutputsNum = 1;
} // namespace

int L2NormalizeGradCpuKernelMod::CheckInputShape(const ShapeVector &output_shape) {
  if (std::any_of(input_shape_list_.begin(), input_shape_list_.end(),
                  [output_shape](ShapeVector item) { return output_shape != item; })) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the dimension of input must be the same as output's";
    return KRET_RESIZE_FAILED;
  }

  auto input_x_shape = input_shape_list_[0];
  if (input_x_shape.size() != 0) {
    if (std::any_of(input_x_shape.begin(), input_x_shape.end(), [](int64_t i) -> bool { return i == 0; })) {
      MS_LOG(ERROR) << "For '" << kernel_name_ << "', the input 'x' can not be null.";
      return KRET_RESIZE_FAILED;
    }
  }
  return KRET_OK;
}

std::vector<size_t> L2NormalizeGradCpuKernelMod::OneDimIndexToHighDimIndex(size_t one_dim_index) {
  std::vector<size_t> high_dim_index;
  high_dim_index.reserve(dim_elem_num_list_.size());
  for (const auto &item : dim_elem_num_list_) {
    high_dim_index.push_back(one_dim_index / item);
    one_dim_index %= item;
  }
  // referred to Copy elision https://en.cppreference.com/w/cpp/language/copy_elision
  // returning a vector won't cause extra vector constructed or moved
  return high_dim_index;
}

void L2NormalizeGradCpuKernelMod::HighDimIndexToOneDimIndex(size_t *one_dim_index,
                                                            const std::vector<size_t> &high_dim_index) {
  *one_dim_index = 0;
  int len = high_dim_index.size();
  for (int i = 0; i < len; i++) {
    *one_dim_index += high_dim_index[i] * dim_elem_num_list_[i];
  }
}

template <typename T>
std::vector<T> L2NormalizeGradCpuKernelMod::GetVector(const std::vector<size_t> &high_dim_index, const T *x) {
  auto x_shape = input_shape_list_[0];
  std::vector<T> x_vector;
  auto idx = IntToSize(axis_);
  x_vector.reserve(LongToSize(x_shape[idx]));
  for (size_t i = 0; i < LongToSize(x_shape[idx]); i++) {
    size_t oneDimIndex = 0;
    std::vector<size_t> tmp_high_dim_index = high_dim_index;
    tmp_high_dim_index[idx] = i;
    HighDimIndexToOneDimIndex(&oneDimIndex, tmp_high_dim_index);
    (void)x_vector.emplace_back(x[oneDimIndex]);
  }
  // referred to Copy elision https://en.cppreference.com/w/cpp/language/copy_elision
  // returning a vector won't cause extra vector constructed or moved
  return x_vector;
}

template <typename T>
void L2NormalizeGradCpuKernelMod::GetSumOfProduct(const std::vector<T> &x_vector, const std::vector<T> &y_vector,
                                                  T *ss) const {
  size_t len = x_vector.size();
  std::vector<T> tmp_vector(len);
  for (size_t i = 0; i < len; i++) {
    tmp_vector[i] = x_vector[i] * y_vector[i];
  }
  const size_t half = 2;
  if (len % half == 1) {
    tmp_vector[0] += tmp_vector[len - 1];
  }
  for (size_t stride = len / half; stride > 0; stride >>= 1) {
    for (size_t i = 0; i < stride; i++) {
      tmp_vector[i] += tmp_vector[i + stride];
    }
    if (stride > half && stride % half == 1) {
      tmp_vector[0] += tmp_vector[stride - 1];
    }
  }
  *ss = tmp_vector[0];
}

template <typename T, typename S>
void L2NormalizeGradCpuKernelMod::GetComplexSumOfProduct(const std::vector<T> &x_vector, const std::vector<T> &y_vector,
                                                         S *ss) const {
  size_t len = x_vector.size();
  std::vector<S> tmp_vector(len);
  for (size_t i = 0; i < len; i++) {
    tmp_vector[i] = x_vector[i].real() * y_vector[i].real() + x_vector[i].imag() * y_vector[i].imag();
  }
  const size_t half = 2;
  if (len % half == 1) {
    tmp_vector[0] += tmp_vector[len - 1];
  }
  for (size_t stride = len / half; stride > 0; stride >>= 1) {
    for (size_t i = 0; i < stride; i++) {
      tmp_vector[i] += tmp_vector[i + stride];
    }
    if (stride > half && stride % half == 1) {
      tmp_vector[0] += tmp_vector[stride - 1];
    }
  }
  *ss = tmp_vector[0];
}

template <typename T>
void L2NormalizeGradCpuKernelMod::GetOutput(const std::vector<T> &input_x_vector, const std::vector<T> &y_vector,
                                            const std::vector<T> &dout_vector, const std::vector<size_t> &high_dim_index,
                                            T *output) const {
  size_t axis_index = high_dim_index[axis_];
  T dout = dout_vector[axis_index];
  T y = y_vector[axis_index];
  T tmp_sum1;
  GetSumOfProduct(y_vector, dout_vector, &tmp_sum1);
  T tmp_sum2;
  GetSumOfProduct(input_x_vector, input_x_vector, &tmp_sum2);
  tmp_sum2 = sqrt(tmp_sum2);
  if (tmp_sum2 >= static_cast<T>(epsilon_)) {
    *output = (dout - y * tmp_sum1) / tmp_sum2;
  } else {
    *output = (dout - y * tmp_sum1) / epsilon_;
  }
}

template <typename T, typename S>
void L2NormalizeGradCpuKernelMod::GetComplexOutput(const std::vector<T> &input_x_vector, const std::vector<T> &y_vector,
                                                   const std::vector<T> &dout_vector, const std::vector<size_t> &high_dim_index,
                                                   T *output) const {
  size_t axis_index = high_dim_index[axis_];
  T dout = dout_vector[axis_index];
  T y = y_vector[axis_index];
  T tmp_sum1;
  GetSumOfProduct(y_vector, dout_vector, &tmp_sum1);
  S tmp_sum2;
  GetComplexSumOfProduct<T, S>(input_x_vector, input_x_vector, &tmp_sum2);
  tmp_sum2 = sqrt(tmp_sum2);

  T tmp = (dout - y * tmp_sum1);
  if (tmp_sum2 >= static_cast<S>(epsilon_)) {
    output[0].real(tmp.real() / tmp_sum2);
    output[0].imag(tmp.imag() / tmp_sum2);
  } else {
    output[0].real(tmp.real() / epsilon_);
    output[0].imag(tmp.imag() / epsilon_);
  }
}

bool L2NormalizeGradCpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                       const std::vector<KernelTensorPtr> &outputs) {
  kernel_name_ = base_operator->name();
  auto l2_normalize_grad_ptr = std::dynamic_pointer_cast<ops::L2NormalizeGrad>(base_operator);
  if (l2_normalize_grad_ptr == nullptr) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', cast 'L2NormalizeGrad' ops failed!";
  }
  epsilon_ = l2_normalize_grad_ptr->get_epsilon();
  axis_origin_ = LongToInt(l2_normalize_grad_ptr->get_axis());
  if (auto ret = MatchKernelFunc(base_operator, inputs, outputs); !ret) {
    return ret;
  }
  return true;
}

int L2NormalizeGradCpuKernelMod::Resize(const BaseOperatorPtr &base_operator,
                                        const std::vector<KernelTensorPtr> &inputs,
                                        const std::vector<KernelTensorPtr> &outputs,
                                        const std::map<uint32_t, tensor::TensorPtr> &) {
  if (auto ret = KernelMod::Resize(base_operator, inputs, outputs); ret != KRET_OK) {
    return ret;
  }
  input_shape_list_.clear();
  for (size_t i = 0; i < kL2NormalizeGradInputsNum; i++) {
    (void)input_shape_list_.emplace_back(inputs[i]->GetShapeVector());
  }
  auto output_shape = outputs[0]->GetShapeVector();
  auto ret = CheckInputShape(output_shape);
  if (ret != KRET_OK) {
    return ret;
  }

  int input_dim_length = SizeToInt(input_shape_list_[0].size());
  axis_ = axis_origin_ < 0 ? (axis_origin_ + input_dim_length) : axis_origin_;

  int output_dim_length = output_shape.size();
  dim_elem_num_list_.resize(output_dim_length, 1);
  for (int i = output_dim_length - 2; i >= 0; i--) {  // from -2 to 0 dim
    auto idx = IntToSize(i);
    dim_elem_num_list_[idx] = LongToSize(output_shape[idx + 1]) * dim_elem_num_list_[idx + 1];
  }
  return KRET_OK;
}

template <typename T>
bool L2NormalizeGradCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs, const std::vector<AddressPtr> &,
                                               const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kL2NormalizeGradInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kL2NormalizeGradOutputsNum, kernel_name_);
  auto input_x = reinterpret_cast<T *>(inputs[0]->addr);
  auto y = reinterpret_cast<T *>(inputs[1]->addr);
  auto dout = reinterpret_cast<T *>(inputs[2]->addr);
  auto output = reinterpret_cast<T *>(outputs[0]->addr);
  auto output_size = outputs[0]->size / sizeof(T);
  auto task = [this, input_x, y, dout, output](size_t start, size_t end) {
    for (size_t i = start; i < end; i++) {
      std::vector<size_t> high_dim_index = OneDimIndexToHighDimIndex(i);
      std::vector<T> input_x_vector = GetVector(high_dim_index, input_x);
      std::vector<T> dout_vector = GetVector(high_dim_index, dout);
      std::vector<T> y_vector = GetVector(high_dim_index, y);
      GetOutput(input_x_vector, y_vector, dout_vector, high_dim_index, &output[i]);
    }
  };
  ParallelLaunchAutoSearch(task, output_size, this, &parallel_search_info_);
  return true;
}

template <typename T, typename S>
bool L2NormalizeGradCpuKernelMod::LaunchComplexKernel(const std::vector<kernel::AddressPtr> &inputs, const std::vector<AddressPtr> &,
                                                      const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kL2NormalizeGradInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kL2NormalizeGradOutputsNum, kernel_name_);
  auto input_x = reinterpret_cast<T *>(inputs[0]->addr);
  auto y = reinterpret_cast<T *>(inputs[1]->addr);
  auto dout = reinterpret_cast<T *>(inputs[2]->addr);
  auto output = reinterpret_cast<T *>(outputs[0]->addr);
  auto output_size = outputs[0]->size / sizeof(T);
  auto task = [this, input_x, y, dout, output](size_t start, size_t end) {
    for (size_t i = start; i < end; i++) {
      std::vector<size_t> high_dim_index = OneDimIndexToHighDimIndex(i);
      std::vector<T> input_x_vector = GetVector(high_dim_index, input_x);
      std::vector<T> dout_vector = GetVector(high_dim_index, dout);
      std::vector<T> y_vector = GetVector(high_dim_index, y);
      GetComplexOutput<T, S>(input_x_vector, y_vector, dout_vector, high_dim_index, &output[i]);
    }
  };
  ParallelLaunchAutoSearch(task, output_size, this, &parallel_search_info_);
  return true;
}

const std::vector<std::pair<KernelAttr, L2NormalizeGradCpuKernelMod::KernelRunFunc>> &L2NormalizeGradCpuKernelMod::GetFuncList() const {
  static const std::vector<std::pair<KernelAttr, L2NormalizeGradCpuKernelMod::KernelRunFunc>> func_list = {
      {KernelAttr()
           .AddInputAttr(kNumberTypeFloat64)
           .AddInputAttr(kNumberTypeFloat64)
           .AddInputAttr(kNumberTypeFloat64)
           .AddOutputAttr(kNumberTypeFloat64),
       &L2NormalizeGradCpuKernelMod::LaunchKernel<double>},
      {KernelAttr()
           .AddInputAttr(kNumberTypeFloat32)
           .AddInputAttr(kNumberTypeFloat32)
           .AddInputAttr(kNumberTypeFloat32)
           .AddOutputAttr(kNumberTypeFloat32),
       &L2NormalizeGradCpuKernelMod::LaunchKernel<float>},
      {KernelAttr()
           .AddInputAttr(kNumberTypeFloat16)
           .AddInputAttr(kNumberTypeFloat16)
           .AddInputAttr(kNumberTypeFloat16)
           .AddOutputAttr(kNumberTypeFloat16),
       &L2NormalizeGradCpuKernelMod::LaunchKernel<float16>},
      {KernelAttr()
           .AddInputAttr(kNumberTypeComplex64)
           .AddInputAttr(kNumberTypeComplex64)
           .AddInputAttr(kNumberTypeComplex64)
           .AddOutputAttr(kNumberTypeComplex64),
       &L2NormalizeGradCpuKernelMod::LaunchComplexKernel<std::complex<float>, float>},
      {KernelAttr()
           .AddInputAttr(kNumberTypeComplex128)
           .AddInputAttr(kNumberTypeComplex128)
           .AddInputAttr(kNumberTypeComplex128)
           .AddOutputAttr(kNumberTypeComplex128),
       &L2NormalizeGradCpuKernelMod::LaunchComplexKernel<std::complex<double>, double>}};

  return func_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, L2NormalizeGrad, L2NormalizeGradCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
