/**
* Copyright 2020-2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/gpu/kernel/math/fft_with_size_gpu_kernel.h"
#include <cmath>
#include <utility>
namespace mindspore {
namespace kernel {
namespace {
#define RANK_MIN 1
#define RANK_MAX 3

// cublas API error checking
#ifndef CUBLAS_CALL
#define CUBLAS_CALL( call )                                                                                        \
{                                                                                                                  \
  auto status = static_cast<cublasStatus_t>( call );                                                               \
  if ( status != CUBLAS_STATUS_SUCCESS ) {                                                                         \
    fprintf( stderr,                                                                                               \
             "ERROR: CUBLAS call \"%s\" in line %d of file %s failed "                                             \
             "with code (%d).\n",                                                                                  \
             #call, __LINE__, __FILE__, status);                                                                   \
    return false;                                                                                                  \
  }                                                                                                                \
}
#endif  // CUBLAS_CALL

// cublas exec scale
#ifndef CUBLAS_EXEC_SCALE
#define CUBLAS_EXEC_SCALE( cublas_exec, real, cu_complex )                                                         \
{                                                                                                                  \
  if (scale_factor_ != 1.0) {                                                                                      \
    auto alpha = static_cast<real>(scale_factor_);                                                                 \
    auto out = static_cast<cu_complex *>(output_ptrs[0]);                                                          \
    CUBLAS_CALL(cublas_exec(scale_plan_, output_items_, &alpha, out, 1));                                          \
  }                                                                                                                \
}
#endif  // CUBLAS_EXEC_SCALE


// cufft API error checking
#ifndef CUFFT_CALL
#define CUFFT_CALL( call )                                                                                         \
{                                                                                                                  \
  auto status = static_cast<cufftResult>( call );                                                                  \
  if ( status != CUFFT_SUCCESS ) {                                                                                 \
    fprintf( stderr,                                                                                               \
             "ERROR: CUFFT call \"%s\" in line %d of file %s failed "                                              \
             "with code (%d).\n",                                                                                  \
             #call, __LINE__, __FILE__, status );                                                                  \
    return false;                                                                                                  \
  }                                                                                                                \
}
#endif  // CUFFT_CALL

// cufft exec switch case
#ifndef CUFFT_EXEC_WITH_DIRECTION
#define CUFFT_EXEC_WITH_DIRECTION( cufft_exec, cufft_complex, cufft_direction )                                    \
{                                                                                                                  \
  auto in = static_cast<cufft_complex *>(input_ptrs[0]);                                                           \
  auto out = static_cast<cufft_complex *>(output_ptrs[0]);                                                         \
  CUFFT_CALL(cufft_exec(cufft_plan_, in, out, cufft_direction));                                                   \
}
#endif  // CUFFT_EXEC_WITH_DIRECTION

#ifndef CUFFT_EXEC_WITHOUT_DIRECTION
#define CUFFT_EXEC_WITHOUT_DIRECTION( cufft_exec, in_complex, out_complex )                                        \
{                                                                                                                  \
  auto in = static_cast<in_complex *>(input_ptrs[0]);                                                              \
  auto out = static_cast<out_complex *>(output_ptrs[0]);                                                           \
  CUFFT_CALL(cufft_exec(cufft_plan_, in, out));                                                                    \
}
#endif  // CUFFT_EXEC_WITHOUT_DIRECTION

enum class FFTNormMode {
  none,       // no normalization
  by_n,       // divide by the product of the lengths of all transformation dimensions
  by_root_n,  // same as above, but sqrt the product
};

FFTNormMode GetNormModeFromString(const std::string &norm_type, const bool is_inverse) {
  if (norm_type == "forward") {
    return is_inverse ? FFTNormMode::by_n : FFTNormMode::none;
  }
  if (norm_type == "backward") {
    return is_inverse ? FFTNormMode::none : FFTNormMode::by_n;
  }
  if (norm_type == "ortho") {
    return FFTNormMode::by_root_n;
  }
  MS_LOG_ERROR << "Get unsupported fft norm type: " << norm_type;
  return FFTNormMode::none;
}

double GetNormScale(const std::string &norm_type, const bool is_inverse, const int n) {
  FFTNormMode norm_mode = GetNormModeFromString(norm_type, is_inverse);
  if (norm_mode == FFTNormMode::none) {
    return 1.0;
  }
  double scale_denom = (norm_mode == FFTNormMode::by_root_n) ? std::sqrt(n) : static_cast<double>(n);
  return 1.0 / scale_denom;
}
}  // namespace
bool FFTWithSizeGpuKernelMod::CheckIODataType(const std::vector<KernelTensorPtr> &inputs,
                                              const std::vector<KernelTensorPtr> &outputs)
{
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    return false;
  }
  // TypeId input_dtype = inputs[0]->GetDtype();
  // TypeId output_dtype = outputs[0]->GetDtype();
  if (is_real_) {  // rfft & irfft
    if (is_inverse_ == 0) { // rfft
      if (index == 0) {  // input_dtype == kNumberTypeFloat32 && output_dtype == kNumberTypeComplex64, R2C, rfft
        cufft_type_ = CUFFT_R2C;
        return true;
      }
      if (index == 1) {  // input_dtype == kNumberTypeFloat64 && output_dtype == kNumberTypeComplex128, D2Z, rfft
        cufft_type_ = CUFFT_D2Z;
        return true;
      }
    } else {  // irfft
      if (index == 2) {  // input_dtype == kNumberTypeComplex64 && output_dtype == kNumberTypeFloat32, C2R, irfft
        cufft_type_ = CUFFT_C2R;
        return true;
      }
      if (index == 3) {  // input_dtype == kNumberTypeComplex128 && output_dtype == kNumberTypeFloat64, Z2D, irfft
        cufft_type_ = CUFFT_Z2D;
        return true;
      }
    }
  } else { // fft & ifft
    if (index == 4) {    // input_dtype == kNumberTypeComplex64 && output_dtype == kNumberTypeComplex64, C2C, fft & ifft
      cufft_type_ = CUFFT_C2C;
      return true;
    }
    if (index == 5) {    // input_dtype == kNumberTypeComplex128 && output_dtype == kNumberTypeComplex128, Z2Z, fft & ifft
      cufft_type_ = CUFFT_Z2Z;
      return true;
    }
  }
  return false;
}

bool FFTWithSizeGpuKernelMod::CheckIODataShape(const std::vector<KernelTensorPtr> &inputs,
                                               const std::vector<KernelTensorPtr> &outputs) {
  if (rank_ > RANK_MAX || rank_ < RANK_MIN) {
    MS_LOG_ERROR << "The value of rank should be in range of [" << RANK_MIN << ", " << RANK_MAX << "].\n";
    return false;
  }
  auto input_shape = inputs[0]->GetShapeVector();
  auto output_shape = outputs[0]->GetShapeVector();
  if (input_shape.size() < static_cast<size_t>(rank_)) {
    MS_LOG_ERROR << "The dimensions of input cannot be less than the number of dimensions to be transformed.\n";
    return false;
  }
  if (input_shape.size() != output_shape.size()) {
    MS_LOG_ERROR << "The dimensions of the input must be same as the output.\n";
    return false;
  }
  for (size_t axis = 0; axis < input_shape.size(); ++axis) {
    if (input_shape[axis] <= 0) {
      MS_LOG_ERROR << "The length of the input at the axis "  << axis << " should be positive.\n";
      return false;
    }
  }
  for (size_t axis = 0; axis + 1 < input_shape.size(); ++axis) {  // axis [0, input_shape.size() - 1)
    if (input_shape[axis] != output_shape[axis]) {
      MS_LOG_ERROR << "The length of the input and output at the axis "  << axis << " should be same.\n";
      return false;
    }
  }
  if (is_real_) {
    if (is_inverse_) {  // irfft
      if (input_shape.back() != (output_shape.back() / 2) + 1) {
        MS_LOG_ERROR << "For irfft, the length of the input and output at the last axis should satisfy ni=(no/2)+1.\n";
        return false;
      }
    } else {  // rfft
      if ((input_shape.back() / 2) + 1 != output_shape.back()) {
        MS_LOG_ERROR << "For rfft, the length of the input and output at the last axis should satisfy (ni/2)+1=no.\n";
        return false;
      }
    }
  } else {  // fft, ifft
    if (input_shape.back() != output_shape.back()) {
      MS_LOG_ERROR << "For fft/ifft, The length of the input and output at the last axis should be same.\n";
      return false;
    }
  }
  return true;
}

bool FFTWithSizeGpuKernelMod::CalMemSizeOfIOData(const std::vector<KernelTensorPtr> &inputs,
                                                 const std::vector<KernelTensorPtr> &outputs) {
  input_size_ = GetTypeByte(TypeIdToType(inputs[0]->GetDtype()));
  if (input_size_ == 0) {
    return false;
  }
  for (auto&& s : inputs[0]->GetShapeVector()) {
    input_size_ *= s;
  }
  output_size_ = GetTypeByte(TypeIdToType(outputs[0]->GetDtype()));
  if (output_size_ == 0) {
    return false;
  }
  for (auto&& s : outputs[0]->GetShapeVector()) {
    output_size_ *= s;
  }
  input_size_list_ = {input_size_};
  output_size_list_ = {output_size_};
  workspace_size_list_ = {};
  return true;
}

bool FFTWithSizeGpuKernelMod::MakeCufftPlan(const std::vector<KernelTensorPtr> &inputs,
                                            const std::vector<KernelTensorPtr> &outputs) {
  if (cufft_plan_ != 0) {  // if there is already a plan, destroy it.
    CUFFT_CALL(cufftDestroy(cufft_plan_));
  }
  auto input_shape = inputs[0]->GetShapeVector();
  auto output_shape = outputs[0]->GetShapeVector();
  int batch = 1;
  for(size_t i = 0; i < input_shape.size() - rank_; i++) {
    batch *= static_cast<int>(input_shape[i]);
  }
  // array of dimensions for fft transformation
  std::vector<int> shape_for_trans(input_shape.end() - rank_, input_shape.end());
  shape_for_trans.back() = static_cast<int>(input_shape.back() > output_shape.back() ? input_shape.back() : output_shape.back());
  std::vector<int> inembed(input_shape.end() - rank_, input_shape.end());
  std::vector<int> onembed(output_shape.end() - rank_, output_shape.end());
  int idist = 1;  // product of all dimensions to be transformed.
  for(auto&& d : inembed) {
    idist *= d;
  }
  int odist = 1;  // product of all dimensions to be transformed.
  for(auto&& d : onembed) {
    odist *= d;
  }
  CUFFT_CALL(cufftCreate(&cufft_plan_));
  CUFFT_CALL(cufftPlanMany(&cufft_plan_, rank_, shape_for_trans.data(),
                           inembed.data(), 1, idist,
                           onembed.data(), 1, odist,
                           cufft_type_, batch));

  if (scale_plan_ != nullptr) {  // if there is already a plan, destroy it.
    CUBLAS_CALL(cublasDestroy_v2(scale_plan_));
  }
  CUBLAS_CALL(cublasCreate_v2(&scale_plan_));
  output_items_ = batch * odist;
  int n = idist > odist ? idist : odist;
  scale_factor_ = GetNormScale(norm_type_, is_inverse_, n);
  return true;
}

bool FFTWithSizeGpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                   const std::vector<KernelTensorPtr> &outputs) {
  // Get attribute
  auto kernel_ptr = std::dynamic_pointer_cast<ops::FFTWithSize>(base_operator);
  kernel_name_ = kernel_ptr->name();
  rank_ = kernel_ptr->get_signal_ndim();
  is_inverse_ = kernel_ptr->get_inverse();
  is_real_ = kernel_ptr->get_real();
//  norm_type_ = kernel_ptr->get_norm();  // TODO: need implement in base_operator
  cufft_direction_ = is_inverse_ ? CUFFT_INVERSE : CUFFT_FORWARD;
  // Check the type & shape of input/output data. Set the type of CUFFT simultaneously.
  if (!CheckIODataType(inputs, outputs)) {  // white list
    MS_LOG_ERROR << "Got a error when checking the TYPE of input/output data.\n";
    return false;
  }
  if (!CheckIODataShape(inputs, outputs)) {  // black list
    MS_LOG_ERROR << "Got a error when checking the SHAPE of input/output data.\n";
    return false;
  }
  // Calculate the memory size of input/output data.
  if (!CalMemSizeOfIOData(inputs, outputs)) {
    MS_LOG_ERROR << "Got a error when calculating the memory size of input/output data.\n";
    return false;
  }
  // Make CUFFT plan
  if (!MakeCufftPlan(inputs, outputs)) {
    MS_LOG_ERROR << "Got a error when making CUFFT plan.\n";
    return false;
  }
  return true;
}

bool FFTWithSizeGpuKernelMod::Resize(const BaseOperatorPtr &base_operator,
                                     const std::vector<KernelTensorPtr> &inputs,
                                     const std::vector<KernelTensorPtr> &outputs,
                                     const std::map<uint32_t, tensor::TensorPtr> &others) { return true; }

bool FFTWithSizeGpuKernelMod::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                     const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  std::vector<void *> input_ptrs = ConvertPtrs(inputs);
  std::vector<void *> work_ptrs = ConvertPtrs(workspace);
  std::vector<void *> output_ptrs = ConvertPtrs(outputs);
  CUFFT_CALL(cufftSetStream(cufft_plan_, static_cast<cudaStream_t>(stream_ptr)));
  CUBLAS_CALL(cublasSetStream_v2(scale_plan_, static_cast<cudaStream_t>(stream_ptr)));
  switch (cufft_type_) {
    case CUFFT_R2C:
      CUFFT_EXEC_WITHOUT_DIRECTION(cufftExecR2C, cufftReal, cufftComplex)
      CUBLAS_EXEC_SCALE(cublasCsscal_v2, float, cuComplex)
      break;
    case CUFFT_D2Z:
      CUFFT_EXEC_WITHOUT_DIRECTION(cufftExecD2Z, cufftDoubleReal, cufftDoubleComplex)
      CUBLAS_EXEC_SCALE(cublasZdscal_v2, double, cuDoubleComplex)
      break;
    case CUFFT_C2R:
      CUFFT_EXEC_WITHOUT_DIRECTION(cufftExecC2R, cufftComplex, cufftReal)
      CUBLAS_EXEC_SCALE(cublasSscal_v2, float, float)
      break;
    case CUFFT_Z2D:
      CUFFT_EXEC_WITHOUT_DIRECTION(cufftExecZ2D, cufftDoubleComplex, cufftDoubleReal)
      CUBLAS_EXEC_SCALE(cublasDscal_v2, double, double)
      break;
    case CUFFT_C2C:
      CUFFT_EXEC_WITH_DIRECTION(cufftExecC2C, cufftComplex, cufft_direction_)
      CUBLAS_EXEC_SCALE(cublasCsscal_v2, float, cuComplex)
      break;
    case CUFFT_Z2Z:
      CUFFT_EXEC_WITH_DIRECTION(cufftExecZ2Z, cufftDoubleComplex, cufft_direction_)
      CUBLAS_EXEC_SCALE(cublasZdscal_v2, double, cuDoubleComplex)
      break;
    default:
      MS_LOG_ERROR << "Unknown cufft type: " << cufft_type_ << "\n";
      return false;
  }
  return true;
}


std::vector<KernelAttr> FFTWithSizeGpuKernelMod::GetOpSupport() {
  static std::vector<KernelAttr> support_list = {
    KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeComplex64),     // R2C, rfft
    KernelAttr().AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeComplex128),    // D2Z
    KernelAttr().AddInputAttr(kNumberTypeComplex64).AddOutputAttr(kNumberTypeFloat32),     // C2R, irfft
    KernelAttr().AddInputAttr(kNumberTypeComplex128).AddOutputAttr(kNumberTypeFloat64),    // Z2D
    KernelAttr().AddInputAttr(kNumberTypeComplex64).AddOutputAttr(kNumberTypeComplex64),   // C2C, fft & ifft
    KernelAttr().AddInputAttr(kNumberTypeComplex128).AddOutputAttr(kNumberTypeComplex128)  // Z2Z
  };
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, FFTWithSize, FFTWithSizeGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
