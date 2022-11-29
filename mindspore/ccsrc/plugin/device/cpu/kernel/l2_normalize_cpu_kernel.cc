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

#include "plugin/device/cpu/kernel/l2_normalize_cpu_kernel.h"
#include "mindspore/core/ops/l2_normalize.h"

#include <algorithm>
#include <complex>
#include <utility>
#include <limits>
#include <string>
#include <map>

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kL2NormalizeInputsNum = 1;
constexpr size_t kL2NormalizeOutputsNum = 1;
} // namespace

bool L2NormalizeCpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                   const std::vector<KernelTensorPtr> &outputs) {
  kernel_name_ = base_operator->name();
  auto kernel_ptr = std::dynamic_pointer_cast<ops::L2Normalize>(base_operator);
  MS_EXCEPTION_IF_NULL(kernel_ptr);
  epsilon_ = kernel_ptr->get_epsilon();
  axis_ = GetValue<int64_t>(base_operator->GetAttr("axis"));
  input_shape_ = inputs[0]->GetShapeVector();
  output_shape_ = outputs[0]->GetShapeVector();
  if (auto ret = MatchKernelFunc(base_operator, inputs, outputs); !ret) {
    return ret;
  }
  return true;
}

int L2NormalizeCpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                    const std::vector<KernelTensorPtr> &outputs,
                                    const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) {
  int ret = KernelMod::Resize(base_operator, inputs, outputs, inputsOnHost);
  if (ret != KRET_OK) {
    return ret;
  }
  auto kernel_ptr = std::dynamic_pointer_cast<ops::L2Normalize>(base_operator);
  MS_EXCEPTION_IF_NULL(kernel_ptr);
  int dims = SizeToInt(input_shape_.size());
  if (axis_ < -dims || axis_ >= dims) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the value of 'axis' must be in [" << -dims << ", " << dims
                      << "), but got: " << axis_;
  }
  if (axis_ < 0) {
    axis_ += SizeToInt(input_shape_.size());
  }
  return KRET_OK;
}

TransposeIterator L2NormalizeCpuKernelMod::GetTranBaseIter(const int dims, int &stride) {
  // Calculate transpose axes and stride
  std::vector<size_t> axes(input_shape_.size());
  size_t k = 0;
  size_t axis_size = IntToSize(axis_);
  for (size_t i = 0; i < IntToSize(dims); ++i) {
    if (i != axis_size) {
      axes[k] = i;
      ++k;
    } else {
      stride *= LongToSize(input_shape_[i]);
    }
  }
  axes[k] = axis_size;

  ShapeVector transpose_shape(input_shape_.size());
  for (size_t i = 0; i < IntToSize(dims); ++i) {
    transpose_shape[i] = input_shape_[axes[i]];
  }
  TransposeIterator tran_base_iter(std::move(transpose_shape), std::move(axes), input_shape_);
  return tran_base_iter;
}

template <typename T>
void L2NormalizeCpuKernelMod::CalcDenominator(const T *input_addr, const size_t reduce_size,
                                              const int dims, std::unique_ptr<T[]> *denominator_addr) {
  int stride = 1;
  TransposeIterator tran_base_iter = GetTranBaseIter(dims, stride);

  auto task = [this, &tran_base_iter, &input_addr, &denominator_addr, stride](size_t start, size_t end) {
    T temp = static_cast<T>(0.0);
    T denominator = static_cast<T>(0.0);
    auto iter = tran_base_iter;
    iter.SetPos(start * stride);
    for (size_t i = start; i < end; ++i) {
      denominator = input_addr[iter.GetPos()];
      denominator = denominator * denominator;
      iter.GenNextPos();
      for (size_t j = 1; j < IntToSize(stride); ++j) {
        temp = input_addr[iter.GetPos()];
        denominator += temp * temp;
        iter.GenNextPos();
      }
      denominator = (denominator > static_cast<T>(epsilon_)) ? denominator : static_cast<T>(epsilon_);
      (*denominator_addr)[i] = sqrt(denominator);
    }
  };
  ParallelLaunchAutoSearch(task, reduce_size, this, &parallel_search_info_);
}

template <typename T, typename S>
void L2NormalizeCpuKernelMod::CalcComplexDenominator(const T *input_addr, const size_t reduce_size,
                                                     const int dims, std::unique_ptr<S[]> *denominator_addr) {
  int stride = 1;
  TransposeIterator tran_base_iter = GetTranBaseIter(dims, stride);

  auto task = [this, &tran_base_iter, &input_addr, &denominator_addr, stride](size_t start, size_t end) {
    S denominator = static_cast<S>(0.0);
    auto iter = tran_base_iter;
    iter.SetPos(start * stride);
    for (size_t i = start; i < end; ++i) {
      S denominator_real = input_addr[iter.GetPos()].real();
      S denominator_imag = input_addr[iter.GetPos()].imag();
      denominator = denominator_real * denominator_real + denominator_imag * denominator_imag;
      iter.GenNextPos();
      for (size_t j = 1; j < IntToSize(stride); ++j) {
        S temp_real = input_addr[iter.GetPos()].real();
        S temp_imag = input_addr[iter.GetPos()].imag();
        denominator += temp_real * temp_real + temp_imag * temp_imag;
        iter.GenNextPos();
      }
      denominator = (denominator > static_cast<S>(epsilon_)) ? denominator : static_cast<S>(epsilon_);
      (*denominator_addr)[i] = sqrt(denominator);
    }
  };
  ParallelLaunchAutoSearch(task, reduce_size, this, &parallel_search_info_);
}

template <typename T>
void L2NormalizeCpuKernelMod::CalcOutput(const T *input_addr, const ShapeVector &reduce_shape,
                                         const size_t output_size, T *output_addr,
                                         std::unique_ptr<T[]> const &denominator_addr) {
  BroadcastIterator broad_base_iter(input_shape_, reduce_shape, output_shape_);
  auto task = [&](size_t start, size_t end) {
    auto iter = broad_base_iter;
    iter.SetPos(start);
    for (size_t i = start; i < end; ++i) {
      T dividend = input_addr[iter.GetInputPosA()];
      T divisor = denominator_addr[iter.GetInputPosB()];
      if (divisor == static_cast<T>(0)) {
        if (dividend == static_cast<T>(0)) {
          output_addr[i] = std::numeric_limits<T>::quiet_NaN();
          continue;
        }
        if (std::numeric_limits<T>::has_infinity) {
          output_addr[i] =
              dividend > static_cast<T>(0) ? std::numeric_limits<T>::infinity() : -std::numeric_limits<T>::infinity();
        } else {
          output_addr[i] = dividend > static_cast<T>(0) ? std::numeric_limits<T>::max() : std::numeric_limits<T>::min();
        }
        continue;
      }
      output_addr[i] = dividend / divisor;
      iter.GenNextPos();
    }
  };
  ParallelLaunchAutoSearch(task, output_size, this, &parallel_search_info_);
}

template <typename T, typename S>
void L2NormalizeCpuKernelMod::CalcComplexOutput(const T *input_addr, const ShapeVector &reduce_shape,
                                                const size_t output_size, T *output_addr,
                                                std::unique_ptr<S[]> const &denominator_addr) {
  BroadcastIterator broad_base_iter(input_shape_, reduce_shape, output_shape_);
  auto task = [&](size_t start, size_t end) {
    auto iter = broad_base_iter;
    iter.SetPos(start);
    for (size_t i = start; i < end; ++i) {
      T dividend = input_addr[iter.GetInputPosA()];
      S divisor = denominator_addr[iter.GetInputPosB()];
      if (divisor == static_cast<S>(0)) {
        if (dividend == static_cast<S>(0)) {
          output_addr[i].real(std::numeric_limits<S>::quiet_NaN());
          output_addr[i].imag(std::numeric_limits<S>::quiet_NaN());
          continue;
        }
        if (std::numeric_limits<S>::has_infinity) {
          output_addr[i].real(
              dividend.real() > static_cast<S>(0) ? std::numeric_limits<S>::infinity() : -std::numeric_limits<S>::infinity());
          output_addr[i].imag(
              dividend.imag() > static_cast<S>(0) ? std::numeric_limits<S>::infinity() : -std::numeric_limits<S>::infinity());
        } else {
          output_addr[i].real(dividend.real() > static_cast<S>(0) ? std::numeric_limits<S>::max() : std::numeric_limits<S>::min());
          output_addr[i].imag(dividend.imag() > static_cast<S>(0) ? std::numeric_limits<S>::max() : std::numeric_limits<S>::min());
        }
        continue;
      }
      output_addr[i].real(dividend.real() / divisor);
      output_addr[i].imag(dividend.imag() / divisor);
      iter.GenNextPos();
    }
  };
  ParallelLaunchAutoSearch(task, output_size, this, &parallel_search_info_);
}

template <typename T>
bool L2NormalizeCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs, const std::vector<AddressPtr> &,
                                           const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kL2NormalizeInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kL2NormalizeOutputsNum, kernel_name_);
  auto input_addr = reinterpret_cast<T *>(inputs[0]->addr);
  auto output_addr = reinterpret_cast<T *>(outputs[0]->addr);

  int dims = SizeToInt(input_shape_.size());
  auto reduce_shape = input_shape_;
  size_t reduce_size = 1;
  reduce_shape[axis_] = 1;
  for (size_t i = 0; i < input_shape_.size(); ++i) {
    reduce_size *= LongToSize(reduce_shape[i]);
  }
  auto denominator_addr = std::make_unique<T[]>(reduce_size);

  (void)CalcDenominator(input_addr, reduce_size, dims, &denominator_addr);

  size_t output_size = outputs[0]->size / sizeof(T);
  (void)CalcOutput(input_addr, reduce_shape, output_size, output_addr, denominator_addr);

  return true;
}

template <typename T, typename S>
bool L2NormalizeCpuKernelMod::LaunchComplexKernel(const std::vector<kernel::AddressPtr> &inputs, const std::vector<AddressPtr> &,
                                                  const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kL2NormalizeInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kL2NormalizeOutputsNum, kernel_name_);
  auto input_addr = reinterpret_cast<T *>(inputs[0]->addr);
  auto output_addr = reinterpret_cast<T *>(outputs[0]->addr);

  int dims = SizeToInt(input_shape_.size());
  auto reduce_shape = input_shape_;
  size_t reduce_size = 1;
  reduce_shape[axis_] = 1;
  for (size_t i = 0; i < input_shape_.size(); ++i) {
    reduce_size *= LongToSize(reduce_shape[i]);
  }
  auto denominator_addr = std::make_unique<S[]>(reduce_size);

  (void)CalcComplexDenominator(input_addr, reduce_size, dims, &denominator_addr);

  size_t output_size = outputs[0]->size / sizeof(T);
  (void)CalcComplexOutput(input_addr, reduce_shape, output_size, output_addr, denominator_addr);

  return true;
}

const std::vector<std::pair<KernelAttr, L2NormalizeCpuKernelMod::KernelRunFunc>> &L2NormalizeCpuKernelMod::GetFuncList() const {
  static const std::vector<std::pair<KernelAttr, L2NormalizeCpuKernelMod::KernelRunFunc>> func_list = {
      {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16),
       &L2NormalizeCpuKernelMod::LaunchKernel<float16>},
      {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
       &L2NormalizeCpuKernelMod::LaunchKernel<float>},
      {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),
       &L2NormalizeCpuKernelMod::LaunchKernel<double>},
      {KernelAttr().AddInputAttr(kNumberTypeComplex64).AddOutputAttr(kNumberTypeComplex64),
       &L2NormalizeCpuKernelMod::LaunchComplexKernel<std::complex<float>, float>},
      {KernelAttr().AddInputAttr(kNumberTypeComplex128).AddOutputAttr(kNumberTypeComplex128),
       &L2NormalizeCpuKernelMod::LaunchComplexKernel<std::complex<double>, double>}};

  return func_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, L2Normalize, L2NormalizeCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
