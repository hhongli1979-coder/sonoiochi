/**
 * Copyright 2024 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http:www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "plugin/device/gpu/kernel/math/correlate_gpu_kernel.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/complex.h"

namespace mindspore {
namespace kernel {
bool CorrelateGpuKernelMod::Init(const std::vector<KernelTensor *> &inputs,
                                 const std::vector<KernelTensor *> &outputs) {
  auto prim = primitive_;
  MS_EXCEPTION_IF_NULL(prim);

  if (inputs.empty() || outputs.empty()) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "' got empty inputs or outputs, which is invalid.";
    return false;
  }
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the kernel type should be in [unit8, uint16, uint32, uint64, int8, "
                  << "int16, int32, int64, float16, float32, float64, complex64, complex128, bool], but got: "
                  << kernel_attr << ".";
    return false;
  }
  data_unit_size_ = abstract::TypeIdSize(kernel_attr.GetOutputAttr(kIndex0).dtype);
  kernel_func_ = func_list_[index].second;
  return true;
}

int CorrelateGpuKernelMod::Resize(const std::vector<KernelTensor *> &inputs,
                                  const std::vector<KernelTensor *> &outputs) {
  for (const auto &input : inputs) {
    // If any input shape contains -1, means input shape is dynamic, so just return do nothing.
    auto input_shape = input->GetShapeVector();
    if (!IsValidShape(input_shape)) {
      return KRET_UNKNOWN_SHAPE;
    }
  }
  ResetResource();
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  data_unit_size_ = abstract::TypeIdSize(kernel_attr.GetOutputAttr(kIndex0).dtype);
  std::vector<int64_t> a_shape = std::vector<int64_t>(inputs.at(kIndex0)->GetDeviceShapeVector().begin(),
                                                      inputs.at(kIndex0)->GetDeviceShapeVector().end());
  size_t a_dims = a_shape.size();
  std::vector<int64_t> v_shape = std::vector<int64_t>(inputs.at(kIndex1)->GetDeviceShapeVector().begin(),
                                                      inputs.at(kIndex1)->GetDeviceShapeVector().end());
  size_t v_dims = v_shape.size();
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
  mode_type_ = static_cast<mindspore::PadMode>(inputs[kIndex2]->GetValueWithCheck<int64_t>());

  out_size_ = long_size_ - short_size_ + 1;
  padded_long_size_ = long_size_;
  copy_start_idx_ = 0;
  if (mode_type_ == mindspore::PadMode::SAME) {
    padded_long_size_ = long_size_ + short_size_ - 1;
    out_size_ = long_size_;
    copy_start_idx_ = short_size_ / 2;
  } else if (mode_type_ == mindspore::PadMode::FULL) {
    padded_long_size_ = long_size_ + 2 * (short_size_ - 1);
    out_size_ = long_size_ + short_size_ - 1;
    copy_start_idx_ = short_size_ - 1;
  }

  workspace_size_list_ = {
    a_size_ * data_unit_size_,   v_size_ * data_unit_size_, padded_long_size_ * data_unit_size_,
    out_size_ * data_unit_size_, v_size_ * data_unit_size_, sizeof(size_t),
  };

  output_size_list_ = {out_size_ * data_unit_size_};
  return KRET_OK;
}

template <typename T_a, typename T_v, typename T_out>
bool CorrelateGpuKernelMod::LaunchKernel(const std::vector<KernelTensor *> &inputs,
                                         const std::vector<KernelTensor *> &workspace,
                                         const std::vector<KernelTensor *> &outputs) {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream_);
  T_a *a_array = GetDeviceAddress<T_a>(inputs, kIndex0);
  T_v *v_array = GetDeviceAddress<T_v>(inputs, kIndex1);
  T_out *output_array = GetDeviceAddress<T_out>(outputs, kIndex0);
  MS_EXCEPTION_IF_NULL(a_array);
  MS_EXCEPTION_IF_NULL(v_array);
  MS_EXCEPTION_IF_NULL(output_array);

  T_out *casted_a_array = GetDeviceAddress<T_out>(workspace, kIndex0);
  T_out *casted_v_array = GetDeviceAddress<T_out>(workspace, kIndex1);
  T_out *padded_long_array = GetDeviceAddress<T_out>(workspace, kIndex2);
  T_out *reverse_out_array = GetDeviceAddress<T_out>(workspace, kIndex3);
  MS_EXCEPTION_IF_NULL(casted_a_array);
  MS_EXCEPTION_IF_NULL(casted_v_array);
  MS_EXCEPTION_IF_NULL(padded_long_array);
  MS_EXCEPTION_IF_NULL(reverse_out_array);

  auto status_cast_a = Cast(a_size_, a_array, casted_a_array, stream);
  CHECK_CUDA_STATUS(status_cast_a, kernel_name_);
  auto status_cast_v = Cast(v_size_, v_array, casted_v_array, stream);
  CHECK_CUDA_STATUS(status_cast_v, kernel_name_);

  T_out *long_array = casted_a_array;
  T_out *short_array = casted_v_array;
  if (!a_ge_v_) {
    long_array = casted_v_array;
    short_array = casted_a_array;
  }

  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaMemsetAsync(padded_long_array, 0, padded_long_size_, stream),
                                     "Init padded long array with cudamemset failed");

  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaMemcpyAsync(padded_long_array + copy_start_idx_, long_array,
                                                     sizeof(T_out) * long_size_, cudaMemcpyDeviceToDevice, stream),
                                     "Copy long array to padded long array failed");

  auto status_conv = CorrelateCalc(padded_long_array, short_array, reverse_out_array, padded_long_size_, short_size_,
                                   mode_type_, device_id_, stream);
  CHECK_CUDA_STATUS(status_conv, kernel_name_);

  if (a_ge_v_) {
    CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
      cudaMemcpyAsync(output_array, reverse_out_array, sizeof(T_out) * out_size_, cudaMemcpyDeviceToDevice, stream),
      "Copy long array to padded long array failed");
  } else {
    size_t *out_size_device = GetDeviceAddress<size_t>(workspace, kIndex4);
    MS_EXCEPTION_IF_NULL(out_size_device);

    CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
      cudaMemcpyAsync(out_size_device, &out_size_, workspace_size_list_[kIndex4], cudaMemcpyHostToDevice, stream),
      "cudaMemcpyAsync for output_shape_ failed");

    auto status = CalReverse1D(reverse_out_array, output_array, out_size_device, out_size_, device_id_, stream);
    CHECK_CUDA_STATUS(status, kernel_name_);
  }
  return true;
}

template <typename T_a, typename T_v, typename T_out>
bool CorrelateGpuKernelMod::LaunchKernelComplex(const std::vector<KernelTensor *> &inputs,
                                                const std::vector<KernelTensor *> &workspace,
                                                const std::vector<KernelTensor *> &outputs) {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream_);
  T_a *a_array = GetDeviceAddress<T_a>(inputs, kIndex0);
  T_v *v_array = GetDeviceAddress<T_v>(inputs, kIndex1);
  T_out *output_array = GetDeviceAddress<T_out>(outputs, kIndex0);
  MS_EXCEPTION_IF_NULL(a_array);
  MS_EXCEPTION_IF_NULL(v_array);
  MS_EXCEPTION_IF_NULL(output_array);

  T_out *casted_a_array = GetDeviceAddress<T_out>(workspace, kIndex0);
  T_out *casted_v_array = GetDeviceAddress<T_out>(workspace, kIndex1);
  T_out *v_conj_array = GetDeviceAddress<T_out>(workspace, kIndex5);
  T_out *padded_long_array = GetDeviceAddress<T_out>(workspace, kIndex2);
  T_out *reverse_out_array = GetDeviceAddress<T_out>(workspace, kIndex3);
  MS_EXCEPTION_IF_NULL(casted_a_array);
  MS_EXCEPTION_IF_NULL(v_conj_array);
  MS_EXCEPTION_IF_NULL(padded_long_array);
  MS_EXCEPTION_IF_NULL(reverse_out_array);
  auto status_cast_a = Cast(a_size_, a_array, casted_a_array, stream);
  CHECK_CUDA_STATUS(status_cast_a, kernel_name_);
  auto status_cast_v = Cast(v_size_, v_array, casted_v_array, stream);
  CHECK_CUDA_STATUS(status_cast_v, kernel_name_);

  auto status_conj = CalConj(casted_v_array, v_conj_array, v_size_, device_id_, stream);
  CHECK_CUDA_STATUS(status_conj, kernel_name_);

  T_out *long_array = casted_a_array;
  T_out *short_array = v_conj_array;
  if (!a_ge_v_) {
    long_array = v_conj_array;
    short_array = casted_a_array;
  }

  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaMemsetAsync(padded_long_array, 0, padded_long_size_, stream),
                                     "Init padded long array with cudamemset failed");

  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaMemcpyAsync(padded_long_array + copy_start_idx_, long_array,
                                                     sizeof(T_out) * long_size_, cudaMemcpyDeviceToDevice, stream),
                                     "Copy long array to padded long array failed");

  auto status_conv = CorrelateCalc(padded_long_array, short_array, reverse_out_array, padded_long_size_, short_size_,
                                   mode_type_, device_id_, stream);
  CHECK_CUDA_STATUS(status_conv, kernel_name_);

  if (a_ge_v_) {
    CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
      cudaMemcpyAsync(output_array, reverse_out_array, sizeof(T_out) * out_size_, cudaMemcpyDeviceToDevice, stream),
      "Copy long array to padded long array failed");
  } else {
    size_t *out_size_device = GetDeviceAddress<size_t>(workspace, kIndex4);
    MS_EXCEPTION_IF_NULL(out_size_device);

    CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
      cudaMemcpyAsync(out_size_device, &out_size_, workspace_size_list_[kIndex4], cudaMemcpyHostToDevice, stream),
      "cudaMemcpyAsync for output_shape_ failed");

    auto status = CalReverse1D(reverse_out_array, output_array, out_size_device, out_size_, device_id_, stream);
    CHECK_CUDA_STATUS(status, kernel_name_);
  }
  return true;
}
using complex64 = mindspore::utils::Complex<float>;
using complex128 = mindspore::utils::Complex<double>;
using float16 = half;

#define CORRELATE_CPU_REG(T1, T2, T3, T4, T5, T6)                 \
  KernelAttr()                                                    \
    .AddInputAttr(T1)                                  /* a */    \
    .AddInputAttr(T2)                                  /* v */    \
    .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64) /* mode */ \
    .AddOutputAttr(T3),                                           \
    &CorrelateGpuKernelMod::LaunchKernel<T4, T5, T6>

#define CORRELATE_CPU_COMPLEX_REG(T1, T2, T3, T4, T5, T6)         \
  KernelAttr()                                                    \
    .AddInputAttr(T1)                                  /* a */    \
    .AddInputAttr(T2)                                  /* v */    \
    .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64) /* mode */ \
    .AddOutputAttr(T3),                                           \
    &CorrelateGpuKernelMod::LaunchKernelComplex<T4, T5, T6>

std::vector<std::pair<KernelAttr, CorrelateGpuKernelMod::CorrelateFunc>> CorrelateGpuKernelMod::func_list_ = {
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

std::vector<KernelAttr> CorrelateGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, CorrelateFunc> &pair) { return pair.first; });
  return support_list;
}
MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, Correlate, CorrelateGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
