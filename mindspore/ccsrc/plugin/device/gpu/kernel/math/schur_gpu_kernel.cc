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

#include "plugin/device/gpu/kernel/math/schur_gpu_kernel.h"
#include <type_traits>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_public/cusolver.h"
#include "plugin/device/gpu/kernel/math/matmul/matmul_wrapper.h"

namespace mindspore {
namespace kernel {

namespace {
inline bool IsComplex(cudaDataType_t type) { return type == CUDA_C_32F || type == CUDA_C_64F; }
}  // namespace

template <typename R>
using Complex = mindspore::utils::Complex<R>;

constexpr size_t kNum2 = 2;
bool SchurGpuKernelMod::Init(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) {
  if (inputs.empty() || outputs.empty()) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "' got empty inputs or outputs, which is invalid.";
    return false;
  }
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the kernel type should be in [float32, float64, complex64, "
                  << "complex128], but got: " << kernel_attr << ".";
    return false;
  }
  kernel_func_ = func_list_[index].second;
  unit_input_size_ = abstract::TypeIdSize(kernel_attr.GetInputAttr(kIndex0).dtype);
  cusolverH_ = device::gpu::GPUDeviceManager::GetInstance().GetCusolverDnHandle();
  cusblasH_ = device::gpu::GPUDeviceManager::GetInstance().GetCublasHandle();
  dtype_ = GetCudaDataType(TypeIdLabel(inputs[kIndex0]->dtype_id()));
  return true;
}


int SchurGpuKernelMod::Resize(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) {
  int ret = KernelMod::Resize(inputs, outputs);
  if (ret != 0) {
    return ret;
  }
  ResetResource();
  dtype_ = GetCudaDataType(TypeIdLabel(inputs[kIndex0]->dtype_id()));
  std::vector<int64_t> output_shape = outputs.at(kIndex0)->GetShapeVector();
  size_t output_elements = std::accumulate(output_shape.begin(), output_shape.end(), 1, std::multiplies<int64_t>());
  if (output_elements == 0) {
    is_null_input_ = true;
  }
  std::vector<size_t> x_shape = std::vector<size_t>(inputs.at(kIndex0)->GetDeviceShapeVector().begin(),
                                                    inputs.at(kIndex0)->GetDeviceShapeVector().end());
  total_size_ = std::accumulate(x_shape.begin(), x_shape.end(), size_t(1), std::multiplies<size_t>());
  input_dims_ = x_shape.size();
  if (input_dims_ < kDim2) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', dimensions must be greater than or equal to 2"
                  << ", but got [" << input_dims_ << "].";
    return KRET_RESIZE_FAILED;
  }
  m_ = x_shape[input_dims_ - kDim1];

  batch_size_ = 1;
  for (size_t i = 0; i < input_dims_ - kDim2; i++) {
    batch_size_ = batch_size_ * x_shape[i];
  }

  // transpose row and col
  for (size_t i = 0; i < input_dims_; ++i) {
    transpose_input_shape_[i] = x_shape[i];
    if (i == input_dims_ - kDim2) {
      transpose_input_axis_[i] = input_dims_ - kDim1;
    } else if (i == input_dims_ - kDim1) {
      transpose_input_axis_[i] = input_dims_ - kDim2;
    } else {
      transpose_input_axis_[i] = i;
    }
  }
  compute_type_ = GetComputeType(dtype_);

  input_size_list_ = {total_size_ * unit_input_size_};
  output_size_list_ = {batch_size_ * m_ * m_ * unit_input_size_, batch_size_ * m_ * m_ * unit_input_size_};
  workspace_size_list_ = {
    batch_size_ * sizeof(int),
    total_size_ * unit_input_size_,
    batch_size_ * m_ * m_ * unit_input_size_,
    batch_size_ * m_ * m_ * unit_input_size_,
    batch_size_ * m_ * unit_input_size_,
    batch_size_ * m_ * m_ * unit_input_size_,
    batch_size_ * m_ * m_ * unit_input_size_,
    batch_size_ * m_ * m_ * unit_input_size_,
  };
  return 0;
}

template <typename T>
void SchurGpuKernelMod::RunQr(T *d_input, T *d_A, T *d_tau, int *dev_info, T *d_output_q, T *d_output_r) {
  const size_t lda = m_;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream_);
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(d_A, d_input, sizeof(T) * m_ * m_, cudaMemcpyDeviceToDevice, stream),
    "copy device A result to host failed");
  int geqrf_work_size = 0;
  cusolver::geqrf_buffersize<T>(cusolverH_, m_, m_, d_A, lda, &geqrf_work_size);
  int orgqr_work_size = 0;
  cusolver::orgqr_buffersize<T>(cusolverH_, m_, m_, m_, d_A, lda, d_tau, &orgqr_work_size);
  int lwork = geqrf_work_size > orgqr_work_size ? geqrf_work_size : orgqr_work_size;

  void *d_work = device::gpu::GPUMemoryAllocator::GetInstance().AllocTensorMem(sizeof(T) * lwork);
  if (d_work == nullptr) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the memory of d_work alloc failed.";
  }
  // compute QR factorization
  cusolver::geqrf<T>(cusolverH_, m_, m_, d_A, lda, d_tau, static_cast<T *>(d_work), lwork, dev_info);
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(d_output_r, d_A, sizeof(T) * m_ * m_, cudaMemcpyDeviceToDevice, stream),
    "Copy to QR factorization device result failed");
  // compute Q=H(1)*H(2)*...*H(K)
  cusolver::orgqr<T>(cusolverH_, m_, m_, m_, d_A, lda, d_tau, static_cast<T *>(d_work), lwork, dev_info);
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(d_output_q, d_A, sizeof(T) * m_ * m_, cudaMemcpyDeviceToDevice, stream),
    "copy device Q result to host failed");
  device::gpu::GPUMemoryAllocator::GetInstance().FreeTensorMem(d_work);
}

template <typename T>
void SchurGpuKernelMod::LaunchSchur(T *d_input, T *d_A, T *d_tau, T *d_output_q, T *d_output_r, int *dev_info,
                                    T *d_output_r_t, T *output_t, T *d_output_q_prod) {
  T h_one = static_cast<T>(1.0f);
  T h_zero = static_cast<T>(0.0f);
  TransposeInfo info;
  info.input_shape = std::vector<int64_t>{m_, m_};
  info.perm = std::vector<int32_t>{1, 0};
  for (size_t batch = 0; batch < batch_size_; ++batch) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream_);
    size_t stride = batch * m_ * m_;
    size_t iter_steps = 40 * m_;
    for(size_t i = 0; i < iter_steps; i++) {
      RunQr(d_input + stride, d_A + stride, d_tau + batch * m_, dev_info + batch,
            d_output_q + stride, d_output_r + stride);
      auto status =
        CalTranspose<T, true>(m_ * m_, d_output_r + stride, info, d_output_r_t + stride, stream);
      if (status != cudaSuccess) {
        MS_LOG(ERROR) << "For `" << kernel_name_ << "`, the transpose cuda Kernel fails to run, the error number is "
                      << status << ", which means " << cudaGetErrorString(status) << ".";
      }
      CalTriu(m_ * m_, d_output_r_t + stride, 0, m_, m_, d_output_r + stride, device_id_, stream);
        CHECK_CUBLAS_RET_WITH_EXCEPT_NOTRACE(
          cublasGemmEx(cusblasH_, transpose_h_, CUBLAS_OP_N, SizeToInt(m_), SizeToInt(m_), SizeToInt(m_), &h_one,
                      d_output_r + stride, dtype_, m_,
                      d_output_q + stride, dtype_, m_,
                      &h_zero, d_input + stride, dtype_, m_,
                      compute_type_, CUBLAS_GEMM_DEFAULT),
          "cublasGemmEx failed. Possible reasons: the GPU is occupied by other processes.");
      if(i == 0) {
        CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
          cudaMemcpyAsync(d_output_q_prod + stride, d_output_q + stride, sizeof(T) * m_ * m_, cudaMemcpyDeviceToDevice,
                          stream), "Copy device result failed");
      } else {
        CHECK_CUBLAS_RET_WITH_EXCEPT_NOTRACE(
          cublasGemmEx(cusblasH_, CUBLAS_OP_N, CUBLAS_OP_N, SizeToInt(m_), SizeToInt(m_), SizeToInt(m_), &h_one,
                       d_output_q_prod + stride, dtype_, m_,
                       d_output_q + stride, dtype_, m_,
                       &h_zero, d_output_q_prod + stride, dtype_, m_,
                       compute_type_, CUBLAS_GEMM_DEFAULT),
          "cublasGemmEx failed. Possible reasons: the GPU is occupied by other processes.");
      }
      status = CalTranspose<T, true>(m_ * m_, d_input + stride, info, output_t + stride, stream);
      if (status != cudaSuccess) {
        MS_LOG(ERROR) << "For `" << kernel_name_ << "`, the transpose cuda Kernel fails to run, the error number is "
                      << status << ", which means " << cudaGetErrorString(status) << ".";
      }
    }
  }
}

// template <typename T>
// void SchurGpuKernelMod::LaunchQr(T *d_input, T *d_A, T *d_tau, T *d_output_q, T *d_output_r, int *dev_info,
//                               T *d_output_r_t, T *output_r) {
//   TransposeInfo info;
//   info.input_shape = std::vector<int64_t>{m_, m_};
//   info.perm = std::vector<int32_t>{1, 0};
//   for (size_t batch = 0; batch < batch_size_; ++batch) {
//     cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream_);
//     RunQr(d_input + batch * m_ * m_, d_A + batch * m_ * m_, d_tau + batch * m_, dev_info + batch,
//           d_output_q + batch * m_ * m_, d_output_r + batch * m_ * m_);
//     auto status =
//       CalTranspose<T, true>(m_ * m_, d_output_r + batch * m_ * m_, info, d_output_r_t + batch * m_ * m_, stream);
//     CHECK_CUDA_STATUS(status, "Transpose called by " + kernel_name_);
//     status =
//       CalTriu(m_ * m_, d_output_r_t + batch * m_ * m_, 0, m_, m_, output_r + batch * m_ * m_, device_id_, stream);
//     CHECK_CUDA_STATUS(status, kernel_name_);
//   }
// }

template <typename T>
bool SchurGpuKernelMod::LaunchKernel(const std::vector<kernel::KernelTensor *> &inputs,
                                    const std::vector<kernel::KernelTensor *> &workspace,
                                    const std::vector<kernel::KernelTensor *> &outputs) {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream_);
  CHECK_CUSOLVER_RET_WITH_ERROR(cusolverDnSetStream(cusolverH_, stream), "CusolverDnSetStream failed");
  T *input = GetDeviceAddress<T>(inputs, kIndex0);
  T *output_t = GetDeviceAddress<T>(outputs, kIndex0);
  T *output_u = GetDeviceAddress<T>(outputs, kIndex1);

  int *dev_info = GetDeviceAddress<int>(workspace, kIndex0);
  T *d_input = GetDeviceAddress<T>(workspace, kIndex1);
  T *d_output_q = GetDeviceAddress<T>(workspace, kIndex2);
  T *d_output_r = GetDeviceAddress<T>(workspace, kIndex3);
  T *d_tau = GetDeviceAddress<T>(workspace, kIndex4);
  T *d_A = GetDeviceAddress<T>(workspace, kIndex5);
  T *d_output_r_t = GetDeviceAddress<T>(workspace, kIndex6);
  T *d_output_q_prod = GetDeviceAddress<T>(workspace, kIndex7);
  MS_EXCEPTION_IF_NULL(dev_info);
  MS_EXCEPTION_IF_NULL(d_input);
  MS_EXCEPTION_IF_NULL(d_output_q);
  MS_EXCEPTION_IF_NULL(d_output_r);
  MS_EXCEPTION_IF_NULL(d_tau);
  MS_EXCEPTION_IF_NULL(d_A);
  MS_EXCEPTION_IF_NULL(d_output_r_t);

  TransposeInfo trans_info;
  for (size_t i = 0; i < input_dims_; ++i) {
    trans_info.input_shape.push_back(static_cast<int64_t>(transpose_input_shape_[i]));
    trans_info.perm.push_back(static_cast<int>(transpose_input_axis_[i]));
  }

  auto s1 = CalTranspose<T, true>(total_size_, input, trans_info, d_input, stream);
  CHECK_CUDA_STATUS(s1, "Transpose called by " + kernel_name_);
  LaunchSchur(d_input, d_A, d_tau, d_output_q, d_output_r, dev_info, d_output_r_t, output_t, d_output_q_prod);
  auto s2 = CalTranspose<T, true>(total_size_, d_output_q_prod, trans_info, output_u, stream);
  // LaunchQr(d_input, d_A, d_tau, d_output_q, d_output_r, dev_info, d_output_r_t, output_t);
  // auto s2 = CalTranspose<T, true>(total_size_, d_output_q, trans_info, output_u, stream);
  CHECK_CUDA_STATUS(s2, "Transpose called by " + kernel_name_);
  return true;
}

std::vector<std::pair<KernelAttr, SchurGpuKernelMod::LaunchKernelFunc>> SchurGpuKernelMod::func_list_ = {
  {KernelAttr()
     .AddInputAttr(kNumberTypeFloat32)
     .AddOutputAttr(kNumberTypeFloat32)
     .AddOutputAttr(kNumberTypeFloat32),
   &SchurGpuKernelMod::LaunchKernel<float>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeFloat64)
     .AddOutputAttr(kNumberTypeFloat64)
     .AddOutputAttr(kNumberTypeFloat64),
   &SchurGpuKernelMod::LaunchKernel<double>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeComplex64)
     .AddOutputAttr(kNumberTypeComplex64)
     .AddOutputAttr(kNumberTypeComplex64),
   &SchurGpuKernelMod::LaunchKernel<Complex<float>>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeComplex128)
     .AddOutputAttr(kNumberTypeComplex128)
     .AddOutputAttr(kNumberTypeComplex128),
   &SchurGpuKernelMod::LaunchKernel<Complex<double>>}};

std::vector<KernelAttr> SchurGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, LaunchKernelFunc> &pair) { return pair.first; });
  return support_list;
}
MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, Schur, SchurGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore