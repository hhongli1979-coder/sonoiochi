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

#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include "plugin/device/gpu/kernel/arrays/lstsq_gpu_kernel.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/matrix_transpose_impl.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/transpose_impl.cuh"

namespace mindspore {
namespace kernel {
namespace {
const int batch_size = 1;
inline cublasStatus_t cublasXgetrfBatched(cublasHandle_t handle, int n, float **a_addr, int m, int *pivo_addr,
                                          int *info_addr) {
  return cublasSgetrfBatched(handle, n, a_addr, m, pivo_addr, info_addr, batch_size);
}

inline cublasStatus_t cublasXgetrfBatched(cublasHandle_t handle, int n, double **a_addr, int m, int *pivo_addr,
                                          int *info_addr) {
  return cublasDgetrfBatched(handle, n, a_addr, m, pivo_addr, info_addr, batch_size);
}

inline cublasStatus_t cublasXgetriBatched(cublasHandle_t handle, int n, float **a_addr, int m, int *pivo_addr,
                                          float **b_addr, int k, int *info_addr) {
  return cublasSgetriBatched(handle, n, a_addr, m, pivo_addr, b_addr, k, info_addr, batch_size);
}

inline cublasStatus_t cublasXgetriBatched(cublasHandle_t handle, int n, double **a_addr, int m, int *pivo_addr,
                                          double **b_addr, int k, int *info_addr) {
  return cublasDgetriBatched(handle, n, a_addr, m, pivo_addr, b_addr, k, info_addr, batch_size);
}

inline cublasStatus_t cublasXgelsBatched(cublasHandle_t handle, cublasOperation_t trans, int m, int n, int k,
                                         double *const A[], int lda, double *const B[], int ldb, int *info) {
  return cublasDgelsBatched(handle, trans, m, n, k, A, lda, B, ldb, info, NULL, batch_size);
}

inline cublasStatus_t cublasXgelsBatched(cublasHandle_t handle, cublasOperation_t trans, int m, int n, int k,
                                         float *const A[], int lda, float *const B[], int ldb, int *info) {
  return cublasSgelsBatched(handle, trans, m, n, k, A, lda, B, ldb, info, NULL, batch_size);
}

}  // namespace
bool LstsqGpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                             const std::vector<KernelTensorPtr> &outputs) {
  kernel_name_ = base_operator->name();
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it does not support this kernel data type: " << kernel_attr;
    return false;
  }
  kernel_func_ = func_list_[index].second;
  type_size_ = GetTypeByte(TypeIdToType(inputs.at(kIndex0)->GetDtype()));
  if (inputs.empty() || outputs.empty()) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "' got empty inputs or outputs, which is invalid.";
    return false;
  }
  handle_blas_ = device::gpu::GPUDeviceManager::GetInstance().GetCublasHandle();
  handle_ = device::gpu::GPUDeviceManager::GetInstance().GetCusolverDnHandle();
  algo_ = CUBLAS_GEMM_DEFAULT;
  dtype_a_ = GetCudaDataType(TypeIdLabel(inputs.at(kIndex0)->GetDtype()));
  dtype_b_ = GetCudaDataType(TypeIdLabel(inputs.at(kIndex1)->GetDtype()));

  return true;
}

bool LstsqGpuKernelMod::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                               const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  cuda_stream_ = reinterpret_cast<cudaStream_t>(stream_ptr);
  CHECK_CUBLAS_RET_WITH_EXCEPT_NOTRACE(cublasSetStream(handle_blas_, cuda_stream_), "cublasSetStream222 failed");
  CHECK_CUSOLVER_RET_WITH_EXCEPT_NOTRACE(cusolverDnSetStream(handle_, cuda_stream_),
                                           "Lstsq kernel cusolverDnSetStream failed");;
  return kernel_func_(this, inputs, workspace, outputs);
}

int LstsqGpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                    const std::vector<KernelTensorPtr> &outputs,
                                    const std::map<uint32_t, tensor::TensorPtr> &) {
  auto dtype = inputs.at(kIndex0)->GetDtype();
  input_size_list_.clear();
  output_size_list_.clear();
  workspace_size_list_.clear();

  std::vector<int64_t> a_shape_ = inputs[0]->GetShapeVector();
  std::vector<int64_t> b_shape_ = inputs[1]->GetShapeVector();
  std::vector<int64_t> output_shape_ = outputs[0]->GetShapeVector();
  m_ = a_shape_[0];
  n_ = a_shape_[1];
  if (b_shape_.size() == 1) {
    k_ = 1;
  } else {
    k_ = b_shape_[1];
  }
  if (m_ < n_) {
    flag_ = false;
  }
  auto x_num = 0;

  l_work_ = 100000000;
//  if (dtype == kNumberTypeFloat64) {
//    CHECK_CUSOLVER_RET_WITH_EXCEPT_NOTRACE(
//      cusolverDnDDgels_bufferSize(handle_, m_, n_, k_, NULL, m_, NULL, m_, NULL, n_, NULL, &l_work_),
//      "cusolver calculate buffer fail");
//  } else if (dtype == kNumberTypeFloat32) {
//    CHECK_CUSOLVER_RET_WITH_EXCEPT_NOTRACE(
//      cusolverDnSSgels_bufferSize(handle_, m_, n_, k_, NULL, m_, NULL, m_, NULL, n_, NULL, &l_work_),
//      "cusolver calculate buffer fail");
//  }
  a_size_ = m_ * n_ * type_size_;
  b_size_ = m_ * k_ * type_size_;
  x_size_ = n_ * k_ * type_size_;
  a_inv_size_ = m_ * m_ * type_size_;
  input_size_list_.push_back(a_size_);
  input_size_list_.push_back(b_size_);
  output_size_list_.push_back(x_size_);
  if (flag_) {
    workspace_size_list_ = {
      a_size_,
      b_size_,
      b_size_,
      sizeof(int),
      l_work_ * type_size_,
      2 * sizeof(size_t),
      2 * sizeof(size_t),
      sizeof(dtype),
      sizeof(dtype),
    };
  } else {
    workspace_size_list_ = {
      a_inv_size_,
      a_inv_size_,
      a_size_,
      sizeof(dtype),
      sizeof(dtype),
      m_ * sizeof(int),
      sizeof(int),
    };
  }
  workspace_size_list_.push_back(x_num * type_size_);
  return KRET_OK;
}

template <typename T>
bool LstsqGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                     const std::vector<AddressPtr> &outputs) {
  T *A = GetDeviceAddress<T>(inputs, kIndex0);
  T *B = GetDeviceAddress<T>(inputs, kIndex1);
  T *output = GetDeviceAddress<T>(outputs, kIndex0);
  if (flag_) {
    auto mat_A = GetDeviceAddress<T>(workspace, kIndex0);
    auto mat_B = GetDeviceAddress<T>(workspace, kIndex1);
    auto mat_X = GetDeviceAddress<T>(workspace, kIndex2);
//    auto dinfo = GetDeviceAddress<int>(workspace, kIndex3);
//    auto d_work = GetDeviceAddress<size_t>(workspace, kIndex4);
    auto a_batch_addr = GetDeviceAddress<T *>(workspace, kIndex5);
    auto b_batch_addr = GetDeviceAddress<T *>(workspace, kIndex6);
    std::vector<T *> b_addr;
    std::vector<T *> a_addr;

//    CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
//      cudaMemcpyAsync(mat_A, A, inputs[kIndex0]->size, cudaMemcpyHostToDevice, cuda_stream_),
//      "memcpy input a workspace failed");
//    CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
//      cudaMemcpyAsync(mat_B, B, inputs[kIndex1]->size, cudaMemcpyHostToDevice, cuda_stream_),
//      "memcpy input b workspace failed");

    MatrixTranspose(A, LongToSize(m_ * n_), m_, n_, mat_A, device_id_, cuda_stream_);
    MatrixTranspose(B, LongToSize(m_ * k_), m_, k_, mat_B, device_id_, cuda_stream_);
    a_addr.push_back(mat_A);
    b_addr.push_back(mat_B);
    CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
      cudaMemcpyAsync(a_batch_addr, a_addr.data(), sizeof(T *), cudaMemcpyHostToDevice, cuda_stream_),
      "cuda memcopy failed");
    CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
      cudaMemcpyAsync(b_batch_addr, b_addr.data(), sizeof(T *), cudaMemcpyHostToDevice, cuda_stream_),
      "cuda memcopy failed");
    int info = 0;
    CHECK_CUBLAS_RET_WITH_EXCEPT_NOTRACE(cublasXgelsBatched(handle_blas_, CUBLAS_OP_N, m_, n_, k_, a_batch_addr, m_, b_batch_addr, m_, &info),
                                         "cublas trsm batched Fail");

    std::vector<T> tmp(m_ * k_,0);
    CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
      cudaMemcpyAsync(tmp.data(), mat_B, b_size_, cudaMemcpyDeviceToHost, cuda_stream_),
      "memcpy tmp workspace failed");
    for(int i =0;i<m_*k_;i++) printf("tmp is %f\n", tmp[i]);
//    T r[n_ * k_];
    std::vector<T> r(n_ * k_, 0);
    for (int j = 0; j < k_; j++) {
      for (int i = 0; i < n_; i++) {
        r[j * n_ + i] = tmp[j * m_ + i];
      }
    }
    for(int i =0;i<n_*k_;i++) printf("r is %f\n", r[i]);
    CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
      cudaMemcpyAsync(mat_X, r.data(), n_ * k_, cudaMemcpyHostToDevice, cuda_stream_),
      "memcpy output workspace failed");
//    for(int i = 0; i < k_; i++) {
//      CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
//        cudaMemcpyAsync(mat_X+i*n_, mat_B+i*m_, n_, cudaMemcpyDeviceToDevice, cuda_stream_),
//        "memcpy output workspace failed");
//    }
    std::vector<T> tmp1(n_ * k_, 0);
    CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
      cudaMemcpyAsync(tmp1.data(), mat_X, x_size_, cudaMemcpyDeviceToHost, cuda_stream_),
      "memcpy tmp workspace failed");
    for(int i =0;i<n_*k_;i++) printf("tmp1 is %f\n", tmp1[i]);


//    int iter = 0;
//    if (std::is_same<T, double>::value) {
//      CHECK_CUSOLVER_RET_WITH_EXCEPT_NOTRACE(
//        cusolverDnDDgels(handle_, m_, n_, k_, reinterpret_cast<double *>(mat_A), m_, reinterpret_cast<double *>(mat_B),
//                         m_, reinterpret_cast<double *>(mat_X), n_, d_work, l_work_, &iter, dinfo),
//        "cusolver lstsq fail");
//    } else if(std::is_same<T, float>::value) {
//      CHECK_CUSOLVER_RET_WITH_EXCEPT_NOTRACE(
//        cusolverDnSSgels(handle_, m_, n_, k_, reinterpret_cast<float *>(mat_A), m_, reinterpret_cast<float *>(mat_B),
//                         m_, reinterpret_cast<float *>(mat_X), n_, d_work, l_work_, &iter, dinfo),
//        "cusolver lstsq fail");
//    }
    size_t xshape[2] = {IntToSize(k_), IntToSize(n_)};
    size_t host_transpose_x_axis[2] = {1, 0};
    auto x_shape = GetDeviceAddress<size_t>(workspace, kIndex5);
    auto x_axis = GetDeviceAddress<size_t>(workspace, kIndex6);
    CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
      cudaMemcpyAsync(x_shape, xshape, sizeof(size_t) * 2, cudaMemcpyHostToDevice, cuda_stream_),
      "memcpy output shape workspace failed");
    CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
      cudaMemcpyAsync(x_axis, host_transpose_x_axis, sizeof(size_t) * 2, cudaMemcpyHostToDevice, cuda_stream_),
      "memcpy output axis workspace failed");
    CalTranspose(n_ * k_, mat_X, x_shape, x_axis, 2, output, cuda_stream_);
//    CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
//      cudaMemcpyAsync(output, mat_X, , cudaMemcpyDeviceToDevice, cuda_stream_),
//      "memcpy output workspace failed");



//      CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
//      cudaMemcpyAsync(output, mat_B, x_size_, cudaMemcpyDeviceToDevice, cuda_stream_),
//      "memcpy output workspace failed");

  } else {
    auto mat_AAT = GetDeviceAddress<T>(workspace, kIndex0);
    auto mat_A_inv = GetDeviceAddress<T>(workspace, kIndex1);
    auto mat_AA_inv = GetDeviceAddress<T>(workspace, kIndex2);
    auto a_batch_addr = GetDeviceAddress<T *>(workspace, kIndex3);
    auto inv_batch_addr = GetDeviceAddress<T *>(workspace, kIndex4);
    auto pivo_addr = GetDeviceAddress<int>(workspace, kIndex5);
    auto info_addr = GetDeviceAddress<int>(workspace, kIndex6);
    std::vector<T *> inv_addr;
    std::vector<T *> a_addr;
    a_addr.push_back(mat_AAT);
    inv_addr.push_back(mat_A_inv);

    const T alpha = 1.0f;
    const T beta = 0.0f;
    cudaDataType_t compute_type = (dtype_a_ == CUDA_R_64F) ? CUDA_R_64F : CUDA_R_32F;
    CHECK_CUBLAS_RET_WITH_EXCEPT_NOTRACE(
      cublasGemmEx(handle_blas_, CUBLAS_OP_T, CUBLAS_OP_N, m_, m_, n_, &alpha, A, dtype_a_, n_, A, dtype_a_, n_, &beta, mat_AAT,
                   dtype_a_, m_, compute_type, algo_), "cublasSgemm Call Fail");
//    std::vector<T> tmp(m_*m_,0);
//    CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
//      cudaMemcpyAsync(tmp.data(), mat_AAT, m_*m_*type_size_, cudaMemcpyDeviceToHost, cuda_stream_),
//      "memcpy tmp workspace failed");
    CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
      cudaMemcpyAsync(a_batch_addr, a_addr.data(), sizeof(T *), cudaMemcpyHostToDevice, cuda_stream_),
      "cuda memcopy failed");
    CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
      cudaMemcpyAsync(inv_batch_addr, inv_addr.data(), sizeof(T *), cudaMemcpyHostToDevice, cuda_stream_),
      "cuda memcopy failed");
    CHECK_CUBLAS_RET_WITH_EXCEPT_NOTRACE(cublasXgetrfBatched(handle_blas_, m_, a_batch_addr, m_, pivo_addr, info_addr),
                                         "cublas trsm batched Fail");
    CHECK_CUBLAS_RET_WITH_EXCEPT_NOTRACE(
      cublasXgetriBatched(handle_blas_, m_, a_batch_addr, m_, pivo_addr, inv_batch_addr, m_, info_addr),
      "cublas trsm batched Fail");
//    std::vector<T> tmp1(m_*m_,0);
//    CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
//      cudaMemcpyAsync(tmp1.data(), mat_A_inv, m_*m_*type_size_, cudaMemcpyDeviceToHost, cuda_stream_),
//      "memcpy tmp1 workspace failed");
    CHECK_CUBLAS_RET_WITH_EXCEPT_NOTRACE(
      cublasGemmEx(handle_blas_, CUBLAS_OP_N, CUBLAS_OP_T, m_, n_, m_, &alpha, mat_A_inv, dtype_a_, m_, A, dtype_a_,
                   n_, &beta, mat_AA_inv, dtype_a_, m_, compute_type, algo_), "cublasSgemm2 Call Fail");

    CHECK_CUBLAS_RET_WITH_EXCEPT_NOTRACE(
      cublasGemmEx(handle_blas_, CUBLAS_OP_N, CUBLAS_OP_N, k_, n_, m_, &alpha, B, dtype_b_, k_, mat_AA_inv, dtype_a_,
                   m_, &beta, output, dtype_a_, k_, compute_type, algo_), "cublasSgemm3 Call Fail");
  }
  return true;
}


std::vector<std::pair<KernelAttr, LstsqGpuKernelMod::KernelFunc>>
  LstsqGpuKernelMod::func_list_ = {
    {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
     &LstsqGpuKernelMod::LaunchKernel<float>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),
     &LstsqGpuKernelMod::LaunchKernel<double>}};

std::vector<KernelAttr> LstsqGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, KernelFunc> &pair) { return pair.first; });
  return support_list;
}
MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, Lstsq, LstsqGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
