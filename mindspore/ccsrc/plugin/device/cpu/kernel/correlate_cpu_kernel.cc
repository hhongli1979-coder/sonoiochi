/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "plugin/device/cpu/kernel/correlate_cpu_kernel.h"
#include <functional>
#include <algorithm>
#include <utility>
#include <memory>
#include <complex>

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kIndexA = 0;
constexpr size_t kIndexV = 1;
constexpr size_t kIndexMode = 2;
constexpr size_t kIndexCastedA = 0;
constexpr size_t kIndexCastedV = 1;
constexpr size_t kIndexPadLongArr = 2;
constexpr size_t kIndexOut = 0;
using complex64 = std::complex<float>;
using complex128 = std::complex<double>;
}  // namespace

template <typename T>
void CorrelateCpuKernelMod::CorrelatePad(T *source_array, T *padded_array, int64_t padded_array_size) {
  for (int64_t i = 0; i < padded_array_size; i++) {
    padded_array[i] = (T)0;
  }
  int start = 0;
  if (mode_type_ == mindspore::PadMode::FULL) {
    start = short_size_ - 1;
  } else if (mode_type_ == mindspore::PadMode::SAME) {
    start = short_size_ / 2;
  }
  for (int64_t i = 0; i < long_size_; i++) {
    padded_array[start + i] = source_array[i];
  }
}

bool CorrelateCpuKernelMod::Init(const std::vector<KernelTensor *> &inputs,
                                 const std::vector<KernelTensor *> &outputs) {
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(EXCEPTION) << kernel_name_ << " valid cpu kernel does not support this kernel data type: " << kernel_attr;
  }
  kernel_func_ = func_list_[index].second;
  data_unit_size_ = abstract::TypeIdSize(kernel_attr.GetOutputAttr(kIndexOut).dtype);
  return true;
}

int CorrelateCpuKernelMod::Resize(const std::vector<KernelTensor *> &inputs,
                                  const std::vector<KernelTensor *> &outputs) {
  if (int ret = KernelMod::Resize(inputs, outputs); ret != KRET_OK) {
    return ret;
  }
  std::vector<int64_t> a_shape = inputs[kIndex0]->GetShapeVector();
  std::vector<int64_t> v_shape = inputs[kIndex1]->GetShapeVector();
  auto mode = inputs[kIndex2]->GetValueWithCheck<int64_t>();
  mode_type_ = static_cast<mindspore::PadMode>(mode);
  auto a_dims = a_shape.size();
  auto v_dims = v_shape.size();
  if (a_dims != kIndex1 || v_dims != kIndex1) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the dimension of 'a' and 'v' should be 1-D, but got 'a' at"
                      << a_dims << "-D and 'v' at " << v_dims << "-D.";
  }
  a_size_ = a_shape[0];
  v_size_ = v_shape[0];
  if (a_size_ == 0 || v_size_ == 0) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', input 'a' and 'v' should not be empty, but got 'a' at ("
                      << a_size_ << ") and 'v' at (" << v_dims << ").";
  }

  a_ge_v_ = a_size_ >= v_size_;
  if (a_ge_v_) {
    long_size_ = a_size_;
    short_size_ = v_size_;
  } else {
    long_size_ = v_size_;
    short_size_ = a_size_;
  }

  out_size_ = long_size_ - short_size_ + 1;
  padded_long_size_ = long_size_;
  if (mode_type_ == mindspore::PadMode::SAME) {
    padded_long_size_ = long_size_ + short_size_ - 1;
    out_size_ = long_size_;
  } else if (mode_type_ == mindspore::PadMode::FULL) {
    padded_long_size_ = long_size_ + 2 * (short_size_ - 1);
    out_size_ = long_size_ + short_size_ - 1;
  }

  (void)workspace_size_list_.emplace_back(a_size_ * data_unit_size_);
  (void)workspace_size_list_.emplace_back(v_size_ * data_unit_size_);
  (void)workspace_size_list_.emplace_back(padded_long_size_ * data_unit_size_);
  return KRET_OK;
}

template <typename T_in>
void CastToComplex(T_in *in, complex64 *out) {
  float realValue = static_cast<float>(*in);
  *out = complex64(realValue, 0.0f);
}

void CastToComplex(complex64 *in, complex64 *out) { *out = static_cast<complex64>(*in); }

void CastToComplex(complex128 *in, complex64 *out) { *out = static_cast<complex64>(*in); }

template <typename T_in>
void CastToComplex(T_in *in, complex128 *out) {
  double realValue = static_cast<double>(*in);
  *out = complex128(realValue, 0.0);
}

void CastToComplex(complex64 *in, complex128 *out) { *out = static_cast<complex128>(*in); }

void CastToComplex(complex128 *in, complex128 *out) { *out = static_cast<complex128>(*in); }

template <typename T_a, typename T_v, typename T_out>
bool CorrelateCpuKernelMod::LaunchKernel(const std::vector<kernel::KernelTensor *> &inputs,
                                         const std::vector<KernelTensor *> &workspace,
                                         const std::vector<kernel::KernelTensor *> &outputs) {
  T_a *a_array = reinterpret_cast<T_a *>(inputs[kIndexA]->device_ptr());
  T_v *v_array = reinterpret_cast<T_v *>(inputs[kIndexV]->device_ptr());
  T_out *casted_a_array = reinterpret_cast<T_out *>(workspace[kIndexCastedA]->device_ptr());
  T_out *casted_v_array = reinterpret_cast<T_out *>(workspace[kIndexCastedV]->device_ptr());
  T_out *long_array = reinterpret_cast<T_out *>(workspace[kIndexPadLongArr]->device_ptr());
  T_out *out_array = reinterpret_cast<T_out *>(outputs[kIndexOut]->device_ptr());

  for (int64_t i = 0; i < a_size_; i++) {
    casted_a_array[i] = static_cast<T_out>(a_array[i]);
  }
  for (int64_t i = 0; i < v_size_; i++) {
    casted_v_array[i] = static_cast<T_out>(v_array[i]);
  }

  // step1: get padded array witch depend on mode
  T_out *short_array;
  if (a_ge_v_) {
    short_array = casted_v_array;
    CorrelatePad<T_out>(casted_a_array, long_array, padded_long_size_);
  } else {
    short_array = casted_a_array;
    CorrelatePad<T_out>(casted_v_array, long_array, padded_long_size_);
  }

  // step2: calculate convolution
  auto task = [&long_array, &short_array, &out_array, this](int64_t start, int64_t end) {
    for (int64_t out_id = start; out_id < end; ++out_id) {
      T_out sum_temp = static_cast<T_out>(0);
      for (int64_t dot_id = 0; dot_id < short_size_; dot_id++) {
        sum_temp += long_array[SizeToLong(out_id) + dot_id] * short_array[dot_id];
      }
      out_array[out_id] = sum_temp;
    }
  };
  ParallelLaunchAutoSearch(task, static_cast<size_t>(out_size_), this, &parallel_search_info_);

  // step3: if a is shorter than v, then we should reverse the result
  if (a_ge_v_ == false) {
    for (int i = 0; i < out_size_ / 2; i++) {
      std::swap(out_array[i], out_array[out_size_ - 1 - i]);
    }
  }
  return true;
}

template <typename T_a, typename T_v, typename T_out>
bool CorrelateCpuKernelMod::LaunchComplexKernel(const std::vector<kernel::KernelTensor *> &inputs,
                                                const std::vector<KernelTensor *> &workspace,
                                                const std::vector<kernel::KernelTensor *> &outputs) {
  T_a *a_array = reinterpret_cast<T_a *>(inputs[kIndexA]->device_ptr());
  T_v *v_array = reinterpret_cast<T_v *>(inputs[kIndexV]->device_ptr());
  T_out *casted_a_array = reinterpret_cast<T_out *>(workspace[kIndexCastedA]->device_ptr());
  T_out *casted_v_array = reinterpret_cast<T_out *>(workspace[kIndexCastedV]->device_ptr());
  T_out *long_array = reinterpret_cast<T_out *>(workspace[kIndexPadLongArr]->device_ptr());
  T_out *out_array = reinterpret_cast<T_out *>(outputs[kIndexOut]->device_ptr());

  for (int64_t i = 0; i < a_size_; i++) {
    CastToComplex(a_array + i, casted_a_array + i);
  }
  for (int64_t i = 0; i < v_size_; i++) {
    CastToComplex(v_array + i, casted_v_array + i);
  }

  // step0: get conjugate v
  auto conj_v_task = [&casted_v_array, this](size_t start, size_t end) {
    for (size_t i = start; i < end; i++) {
      casted_v_array[i] = static_cast<T_out>(std::conj(casted_v_array[i]));
    }
  };
  ParallelLaunchAutoSearch(conj_v_task, v_size_, this, &parallel_search_info_);

  // step1: get padded array witch depend on mode
  int64_t out_size = long_size_ - short_size_ + 1;
  int64_t padded_long_size = long_size_;
  if (mode_type_ == mindspore::PadMode::SAME) {
    padded_long_size = long_size_ + short_size_ - 1;
    out_size = long_size_;
  } else if (mode_type_ == mindspore::PadMode::FULL) {
    padded_long_size = long_size_ + 2 * (short_size_ - 1);
    out_size = long_size_ + short_size_ - 1;
  }
  T_out *short_array;
  if (a_ge_v_) {
    short_array = casted_v_array;
    CorrelatePad<T_out>(casted_a_array, long_array, padded_long_size);
  } else {
    short_array = casted_a_array;
    CorrelatePad<T_out>(casted_v_array, long_array, padded_long_size);
  }

  // step2: calculate convolution
  auto task = [&long_array, &short_array, &out_array, this](int64_t start, int64_t end) {
    for (int64_t out_id = start; out_id < end; ++out_id) {
      T_out sum_temp = static_cast<T_out>(0);
      for (int64_t dot_id = 0; dot_id < short_size_; dot_id++) {
        sum_temp += long_array[SizeToLong(out_id) + dot_id] * short_array[dot_id];
      }
      out_array[out_id] = sum_temp;
    }
  };
  ParallelLaunchAutoSearch(task, out_size, this, &parallel_search_info_);

  // step3: if a is shorter than v, then we should reverse the result
  if (a_ge_v_ == false) {
    for (int i = 0; i < out_size / 2; i++) {
      std::swap(out_array[i], out_array[out_size - 1 - i]);
    }
  }
  return true;
}

#define CORRELATE_CPU_REG(T1, T2, T3, T4, T5, T6)                 \
  KernelAttr()                                                    \
    .AddInputAttr(T1)                                  /* a */    \
    .AddInputAttr(T2)                                  /* v */    \
    .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64) /* mode */ \
    .AddOutputAttr(T3),                                           \
    &CorrelateCpuKernelMod::LaunchKernel<T4, T5, T6>

#define CORRELATE_CPU_COMPLEX_REG(T1, T2, T3, T4, T5, T6)         \
  KernelAttr()                                                    \
    .AddInputAttr(T1)                                  /* a */    \
    .AddInputAttr(T2)                                  /* v */    \
    .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64) /* mode */ \
    .AddOutputAttr(T3),                                           \
    &CorrelateCpuKernelMod::LaunchComplexKernel<T4, T5, T6>

std::vector<std::pair<KernelAttr, CorrelateCpuKernelMod::CorrelateFunc>> CorrelateCpuKernelMod::func_list_ = {
  {CORRELATE_CPU_REG(kNumberTypeFloat16, kNumberTypeFloat16, kNumberTypeFloat16, float16, float16, float16)},
  {CORRELATE_CPU_REG(kNumberTypeFloat16, kNumberTypeFloat32, kNumberTypeFloat32, float16, float, float)},
  {CORRELATE_CPU_REG(kNumberTypeFloat16, kNumberTypeFloat64, kNumberTypeFloat64, float16, double, double)},
  {CORRELATE_CPU_COMPLEX_REG(kNumberTypeFloat16, kNumberTypeComplex64, kNumberTypeComplex64, float16, complex64,
                             complex64)},
  {CORRELATE_CPU_COMPLEX_REG(kNumberTypeFloat16, kNumberTypeComplex128, kNumberTypeComplex128, float16, complex128,
                             complex128)},
  {CORRELATE_CPU_REG(kNumberTypeFloat16, kNumberTypeInt8, kNumberTypeFloat16, float16, int8_t, float16)},
  {CORRELATE_CPU_REG(kNumberTypeFloat16, kNumberTypeInt32, kNumberTypeFloat16, float16, int32_t, float16)},
  {CORRELATE_CPU_REG(kNumberTypeFloat16, kNumberTypeInt16, kNumberTypeFloat16, float16, int16_t, float16)},
  {CORRELATE_CPU_REG(kNumberTypeFloat16, kNumberTypeInt64, kNumberTypeFloat16, float16, int64_t, float16)},
  {CORRELATE_CPU_REG(kNumberTypeFloat32, kNumberTypeFloat16, kNumberTypeFloat32, float, float16, float)},
  {CORRELATE_CPU_REG(kNumberTypeFloat32, kNumberTypeFloat32, kNumberTypeFloat32, float, float, float)},
  {CORRELATE_CPU_REG(kNumberTypeFloat32, kNumberTypeFloat64, kNumberTypeFloat64, float, double, double)},
  {CORRELATE_CPU_COMPLEX_REG(kNumberTypeFloat32, kNumberTypeComplex64, kNumberTypeComplex64, float, complex64,
                             complex64)},
  {CORRELATE_CPU_COMPLEX_REG(kNumberTypeFloat32, kNumberTypeComplex128, kNumberTypeComplex128, float, complex128,
                             complex128)},
  {CORRELATE_CPU_REG(kNumberTypeFloat32, kNumberTypeInt8, kNumberTypeFloat32, float, int8_t, float)},
  {CORRELATE_CPU_REG(kNumberTypeFloat32, kNumberTypeInt32, kNumberTypeFloat32, float, int32_t, float)},
  {CORRELATE_CPU_REG(kNumberTypeFloat32, kNumberTypeInt16, kNumberTypeFloat32, float, int16_t, float)},
  {CORRELATE_CPU_REG(kNumberTypeFloat32, kNumberTypeInt64, kNumberTypeFloat32, float, int64_t, float)},
  {CORRELATE_CPU_REG(kNumberTypeFloat64, kNumberTypeFloat16, kNumberTypeFloat64, double, float16, double)},
  {CORRELATE_CPU_REG(kNumberTypeFloat64, kNumberTypeFloat32, kNumberTypeFloat64, double, float, double)},
  {CORRELATE_CPU_REG(kNumberTypeFloat64, kNumberTypeFloat64, kNumberTypeFloat64, double, double, double)},
  {CORRELATE_CPU_COMPLEX_REG(kNumberTypeFloat64, kNumberTypeComplex64, kNumberTypeComplex128, double, complex64,
                             complex128)},
  {CORRELATE_CPU_COMPLEX_REG(kNumberTypeFloat64, kNumberTypeComplex128, kNumberTypeComplex128, double, complex128,
                             complex128)},
  {CORRELATE_CPU_REG(kNumberTypeFloat64, kNumberTypeInt8, kNumberTypeFloat64, double, int8_t, double)},
  {CORRELATE_CPU_REG(kNumberTypeFloat64, kNumberTypeInt32, kNumberTypeFloat64, double, int32_t, double)},
  {CORRELATE_CPU_REG(kNumberTypeFloat64, kNumberTypeInt16, kNumberTypeFloat64, double, int16_t, double)},
  {CORRELATE_CPU_REG(kNumberTypeFloat64, kNumberTypeInt64, kNumberTypeFloat64, double, int64_t, double)},
  {CORRELATE_CPU_COMPLEX_REG(kNumberTypeComplex64, kNumberTypeFloat16, kNumberTypeComplex64, complex64, float16,
                             complex64)},
  {CORRELATE_CPU_COMPLEX_REG(kNumberTypeComplex64, kNumberTypeFloat32, kNumberTypeComplex64, complex64, float,
                             complex64)},
  {CORRELATE_CPU_COMPLEX_REG(kNumberTypeComplex64, kNumberTypeFloat64, kNumberTypeComplex128, complex64, double,
                             complex128)},
  {CORRELATE_CPU_COMPLEX_REG(kNumberTypeComplex64, kNumberTypeComplex64, kNumberTypeComplex64, complex64, complex64,
                             complex64)},
  {CORRELATE_CPU_COMPLEX_REG(kNumberTypeComplex64, kNumberTypeComplex128, kNumberTypeComplex128, complex64, complex128,
                             complex128)},
  {CORRELATE_CPU_COMPLEX_REG(kNumberTypeComplex64, kNumberTypeInt8, kNumberTypeComplex64, complex64, int8_t,
                             complex64)},
  {CORRELATE_CPU_COMPLEX_REG(kNumberTypeComplex64, kNumberTypeInt32, kNumberTypeComplex64, complex64, int32_t,
                             complex64)},
  {CORRELATE_CPU_COMPLEX_REG(kNumberTypeComplex64, kNumberTypeInt16, kNumberTypeComplex64, complex64, int16_t,
                             complex64)},
  {CORRELATE_CPU_COMPLEX_REG(kNumberTypeComplex64, kNumberTypeInt64, kNumberTypeComplex64, complex64, int64_t,
                             complex64)},
  {CORRELATE_CPU_COMPLEX_REG(kNumberTypeComplex128, kNumberTypeFloat16, kNumberTypeComplex128, complex128, float16,
                             complex128)},
  {CORRELATE_CPU_COMPLEX_REG(kNumberTypeComplex128, kNumberTypeFloat32, kNumberTypeComplex128, complex128, float,
                             complex128)},
  {CORRELATE_CPU_COMPLEX_REG(kNumberTypeComplex128, kNumberTypeFloat64, kNumberTypeComplex128, complex128, double,
                             complex128)},
  {CORRELATE_CPU_COMPLEX_REG(kNumberTypeComplex128, kNumberTypeComplex64, kNumberTypeComplex128, complex128, complex64,
                             complex128)},
  {CORRELATE_CPU_COMPLEX_REG(kNumberTypeComplex128, kNumberTypeComplex128, kNumberTypeComplex128, complex128,
                             complex128, complex128)},
  {CORRELATE_CPU_COMPLEX_REG(kNumberTypeComplex128, kNumberTypeInt8, kNumberTypeComplex128, complex128, int8_t,
                             complex128)},
  {CORRELATE_CPU_COMPLEX_REG(kNumberTypeComplex128, kNumberTypeInt32, kNumberTypeComplex128, complex128, int32_t,
                             complex128)},
  {CORRELATE_CPU_COMPLEX_REG(kNumberTypeComplex128, kNumberTypeInt16, kNumberTypeComplex128, complex128, int16_t,
                             complex128)},
  {CORRELATE_CPU_COMPLEX_REG(kNumberTypeComplex128, kNumberTypeInt64, kNumberTypeComplex128, complex128, int64_t,
                             complex128)},
  {CORRELATE_CPU_REG(kNumberTypeInt8, kNumberTypeFloat16, kNumberTypeFloat16, int8_t, float16, float16)},
  {CORRELATE_CPU_REG(kNumberTypeInt8, kNumberTypeFloat32, kNumberTypeFloat32, int8_t, float, float)},
  {CORRELATE_CPU_REG(kNumberTypeInt8, kNumberTypeFloat64, kNumberTypeFloat64, int8_t, double, double)},
  {CORRELATE_CPU_COMPLEX_REG(kNumberTypeInt8, kNumberTypeComplex64, kNumberTypeComplex64, int8_t, complex64,
                             complex64)},
  {CORRELATE_CPU_COMPLEX_REG(kNumberTypeInt8, kNumberTypeComplex128, kNumberTypeComplex128, int8_t, complex128,
                             complex128)},
  {CORRELATE_CPU_REG(kNumberTypeInt8, kNumberTypeInt8, kNumberTypeFloat32, int8_t, int8_t, float)},
  {CORRELATE_CPU_REG(kNumberTypeInt8, kNumberTypeInt32, kNumberTypeFloat32, int8_t, int32_t, float)},
  {CORRELATE_CPU_REG(kNumberTypeInt8, kNumberTypeInt16, kNumberTypeFloat32, int8_t, int16_t, float)},
  {CORRELATE_CPU_REG(kNumberTypeInt8, kNumberTypeInt64, kNumberTypeFloat64, int8_t, int64_t, double)},
  {CORRELATE_CPU_REG(kNumberTypeInt32, kNumberTypeFloat16, kNumberTypeFloat16, int32_t, float16, float16)},
  {CORRELATE_CPU_REG(kNumberTypeInt32, kNumberTypeFloat32, kNumberTypeFloat32, int32_t, float, float)},
  {CORRELATE_CPU_REG(kNumberTypeInt32, kNumberTypeFloat64, kNumberTypeFloat64, int32_t, double, double)},
  {CORRELATE_CPU_COMPLEX_REG(kNumberTypeInt32, kNumberTypeComplex64, kNumberTypeComplex64, int32_t, complex64,
                             complex64)},
  {CORRELATE_CPU_COMPLEX_REG(kNumberTypeInt32, kNumberTypeComplex128, kNumberTypeComplex128, int32_t, complex128,
                             complex128)},
  {CORRELATE_CPU_REG(kNumberTypeInt32, kNumberTypeInt8, kNumberTypeFloat32, int32_t, int8_t, float)},
  {CORRELATE_CPU_REG(kNumberTypeInt32, kNumberTypeInt32, kNumberTypeFloat32, int32_t, int32_t, float)},
  {CORRELATE_CPU_REG(kNumberTypeInt32, kNumberTypeInt16, kNumberTypeFloat32, int32_t, int16_t, float)},
  {CORRELATE_CPU_REG(kNumberTypeInt32, kNumberTypeInt64, kNumberTypeFloat64, int32_t, int64_t, double)},
  {CORRELATE_CPU_REG(kNumberTypeInt16, kNumberTypeFloat16, kNumberTypeFloat16, int16_t, float16, float16)},
  {CORRELATE_CPU_REG(kNumberTypeInt16, kNumberTypeFloat32, kNumberTypeFloat32, int16_t, float, float)},
  {CORRELATE_CPU_REG(kNumberTypeInt16, kNumberTypeFloat64, kNumberTypeFloat64, int16_t, double, double)},
  {CORRELATE_CPU_COMPLEX_REG(kNumberTypeInt16, kNumberTypeComplex64, kNumberTypeComplex64, int16_t, complex64,
                             complex64)},
  {CORRELATE_CPU_COMPLEX_REG(kNumberTypeInt16, kNumberTypeComplex128, kNumberTypeComplex128, int16_t, complex128,
                             complex128)},
  {CORRELATE_CPU_REG(kNumberTypeInt16, kNumberTypeInt8, kNumberTypeFloat32, int16_t, int8_t, float)},
  {CORRELATE_CPU_REG(kNumberTypeInt16, kNumberTypeInt32, kNumberTypeFloat32, int16_t, int32_t, float)},
  {CORRELATE_CPU_REG(kNumberTypeInt16, kNumberTypeInt16, kNumberTypeFloat32, int16_t, int16_t, float)},
  {CORRELATE_CPU_REG(kNumberTypeInt16, kNumberTypeInt64, kNumberTypeFloat64, int16_t, int64_t, double)},
  {CORRELATE_CPU_REG(kNumberTypeInt64, kNumberTypeFloat16, kNumberTypeFloat16, int64_t, float16, float16)},
  {CORRELATE_CPU_REG(kNumberTypeInt64, kNumberTypeFloat32, kNumberTypeFloat32, int64_t, float, float)},
  {CORRELATE_CPU_REG(kNumberTypeInt64, kNumberTypeFloat64, kNumberTypeFloat64, int64_t, double, double)},
  {CORRELATE_CPU_COMPLEX_REG(kNumberTypeInt64, kNumberTypeComplex64, kNumberTypeComplex64, int64_t, complex64,
                             complex64)},
  {CORRELATE_CPU_COMPLEX_REG(kNumberTypeInt64, kNumberTypeComplex128, kNumberTypeComplex128, int64_t, complex128,
                             complex128)},
  {CORRELATE_CPU_REG(kNumberTypeInt64, kNumberTypeInt8, kNumberTypeFloat64, int64_t, int8_t, double)},
  {CORRELATE_CPU_REG(kNumberTypeInt64, kNumberTypeInt32, kNumberTypeFloat64, int64_t, int32_t, double)},
  {CORRELATE_CPU_REG(kNumberTypeInt64, kNumberTypeInt16, kNumberTypeFloat64, int64_t, int16_t, double)},
  {CORRELATE_CPU_REG(kNumberTypeInt64, kNumberTypeInt64, kNumberTypeFloat64, int64_t, int64_t, double)},
};

std::vector<KernelAttr> CorrelateCpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, CorrelateFunc> &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, Correlate, CorrelateCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
