/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_MATH_QR_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_MATH_QR_GPU_KERNEL_H_
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include <type_traits>
#include <vector>
#include <string>
#include "backend/kernel_compiler/gpu/gpu_kernel.h"
#include "backend/kernel_compiler/gpu/gpu_kernel_factory.h"
#include "backend/kernel_compiler/gpu/kernel_constants.h"
#include "backend/kernel_compiler/gpu/cuda_impl/pad_impl.cuh"
#include "backend/kernel_compiler/gpu/cuda_impl/slice_impl.cuh"

namespace mindspore {
namespace kernel {
constexpr auto kAVectorxDimNum = 1;
constexpr auto kAMatrixDimNum = 2;
constexpr auto FULL_MATRICES = "full_matrices";
template <typename T>
class QRGpuKernel : public GpuKernel {
 public:
  QRGpuKernel() = default;
  ~QRGpuKernel() = default;
  const std::vector<size_t> &GetInputSizeList() const override { return input_size_list_; }
  const std::vector<size_t> &GetOutputSizeList() const override { return output_size_list_; }
  const std::vector<size_t> &GetWorkspaceSizeList() const override { return workspace_size_list_; }

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    auto a_addr = GetDeviceAddress<T>(inputs, 0);
    auto q_addr = GetDeviceAddress<T>(outputs, 0);
    auto r_addr = GetDeviceAddress<T>(outputs, 1);

    //    Slice2DKernel(begin_[0], begin_[1], size_[0], size_[1], input_shape_[0], input_shape_[1], input, output,
    //                  reinterpret_cast<cudaStream_t>(stream_ptr));

    //    CalPadGeneral(input_device, output_device, input_shape_device, strides_device, paddings_device, input_size_,
    //                  input_rank_, reinterpret_cast<cudaStream_t>(stream_ptr));

    if (q_addr == NULL) {
      MS_LOG(WARNING) << "For 'QRGpuKernel', input is null.";
      return true;
    }

    T alpha = 1;
    T beta = 0;
    // in order to convert row major matrix a(m x n) to col major matrix a'(m x n),
    // the following operation is equivalent to:
    // a' = a.T.reshape(m, n)
    if constexpr (std::is_same_v<T, float>) {
      CHECK_CUBLAS_RET_WITH_EXCEPT(kernel_node_,
                                   cublasSgeam(blas_handle_, CUBLAS_OP_T, CUBLAS_OP_T, a_row_, a_col_, &alpha, a_addr,
                                               a_col_, &beta, a_addr, a_col_, r_addr, a_row_),
                                   "cublas transpose Fail");
    } else {
      CHECK_CUBLAS_RET_WITH_EXCEPT(kernel_node_,
                                   cublasDgeam(blas_handle_, CUBLAS_OP_T, CUBLAS_OP_T, a_row_, a_col_, &alpha, a_addr,
                                               a_col_, &beta, a_addr, a_col_, r_addr, a_row_),
                                   "cublas transpose Fail");
    }

    int lwork_geqrf = 0;
    int lwork_orgqr = 0;
    int lwork = 0;
    auto k = std::min(a_row_, a_col_);
    if constexpr (std::is_same_v<T, float>) {
      CHECK_CUSOLVER_RET_WITH_EXCEPT(
        kernel_node_, cusolverDnSgeqrf_bufferSize(solver_handle_, a_row_, a_col_, nullptr, a_row_, &lwork_geqrf),
        "cusolver query qr work size fail");
      CHECK_CUSOLVER_RET_WITH_EXCEPT(
        kernel_node_, cusolverDnSorgqr_bufferSize(solver_handle_, a_row_, a_col_, k, nullptr, a_row_, nullptr, &lwork_orgqr),
        "cusolver query qr work size fail");
    } else {
      CHECK_CUSOLVER_RET_WITH_EXCEPT(
        kernel_node_, cusolverDnDgeqrf_bufferSize(solver_handle_, a_row_, a_col_, nullptr, a_row_, &lwork_geqrf),
        "cusolver query qr work size fail");
      CHECK_CUSOLVER_RET_WITH_EXCEPT(
        kernel_node_, cusolverDnDorgqr_bufferSize(solver_handle_, a_row_, a_col_, k, nullptr, a_row_, nullptr, &lwork_orgqr),
        "cusolver query qr work size fail");
    }
    lwork = (lwork_geqrf > lwork_orgqr) ? lwork_geqrf : lwork_orgqr;

    T *d_work = NULL;
    CHECK_CUDA_RET_WITH_EXCEPT(kernel_node_, cudaMalloc((void **)&d_work, sizeof(T) * lwork), "cudaMalloc failed.");
    T *d_tau = NULL;
    CHECK_CUDA_RET_WITH_EXCEPT(kernel_node_, cudaMalloc((void **)&d_tau, sizeof(T) * a_col_), "cudaMalloc failed.");
    int *devInfo = NULL;
    CHECK_CUDA_RET_WITH_EXCEPT(kernel_node_, cudaMalloc((void **)&devInfo, sizeof(int)), "cudaMalloc failed.");

    if constexpr (std::is_same_v<T, float>) {
      CHECK_CUSOLVER_RET_WITH_EXCEPT(
        kernel_node_, cusolverDnSgeqrf(solver_handle_, a_row_, a_col_, r_addr, a_row_, d_tau, d_work, lwork, devInfo),
        "cusolver qr fail.");
    } else {
      CHECK_CUSOLVER_RET_WITH_EXCEPT(
        kernel_node_, cusolverDnDgeqrf(solver_handle_, a_row_, a_col_, r_addr, a_row_, d_tau, d_work, lwork, devInfo),
        "cusolver qr fail.");
    }

    std::vector<size_t> input_shape = r_shape_;
    std::vector<size_t> output_shape = q_shape_;
    size_t input_rank = input_shape.size();
    std::vector<int32_t> flattened_paddings;
    std::vector<size_t> strides;

    // default
    size_t input_size = 1;
    size_t output_size = 1;
    std::vector<std::vector<int64_t>> paddings = {{0, 0}, {SizeToLong(a_row_) - SizeToLong(a_col_), 0}};
    if (paddings.size() != input_rank) {
      MS_LOG(EXCEPTION) << "PadGpuFwdKernel: paddings' size must be equal to the rank of the input.";
    }

    for (size_t i = 0; i < paddings.size(); i++) {
      if (paddings[i].size() != 2) {
        MS_LOG(EXCEPTION) << "PadGpuFwdKernel: each element in paddings must have size 2.";
      }
      flattened_paddings.push_back(paddings[i][0]);
      flattened_paddings.push_back(paddings[i][1]);
    }

    for (size_t i = 0; i < input_rank; i++) {
      input_size *= input_shape[i];
      output_size *= (input_shape[i] + flattened_paddings[2 * i] + flattened_paddings[(2 * i) + 1]);
    }

    strides.resize(input_rank);
    strides[input_rank - 1] = 1;
    for (int32_t i = input_rank - 2; i >= 0; i--) {
      strides[i] = output_shape[i + 1] * strides[i + 1];
    }

    float pad_value = 0.0;
    FillDeviceArray(output_size, q_addr, pad_value, reinterpret_cast<cudaStream_t>(stream_ptr));

    size_t *input_shape_device = GetDeviceAddress<size_t>(workspace, 0);
    size_t *strides_device = GetDeviceAddress<size_t>(workspace, 1);
    int32_t *paddings_device = GetDeviceAddress<int32_t>(workspace, 2);

    CHECK_CUDA_RET_WITH_EXCEPT(kernel_node_,
                               cudaMemcpyAsync(input_shape_device, &input_shape[0], workspace_size_list_[0],
                                               cudaMemcpyHostToDevice, reinterpret_cast<cudaStream_t>(stream_ptr)),
                               "cudaMemcpyAsync for input_shape_ failed");
    CHECK_CUDA_RET_WITH_EXCEPT(kernel_node_,
                               cudaMemcpyAsync(strides_device, &strides[0], workspace_size_list_[1],
                                               cudaMemcpyHostToDevice, reinterpret_cast<cudaStream_t>(stream_ptr)),
                               "cudaMemcpyAsync for strides_ failed");
    CHECK_CUDA_RET_WITH_EXCEPT(kernel_node_,
                               cudaMemcpyAsync(paddings_device, &flattened_paddings[0], workspace_size_list_[2],
                                               cudaMemcpyHostToDevice, reinterpret_cast<cudaStream_t>(stream_ptr)),
                               "cudaMemcpyAsync for paddings_ failed");

    // pad the r, write in the q. output_r_addr --> output_q_addr
    CalPadGeneral(r_addr, q_addr, input_shape_device, strides_device, paddings_device, input_size, input_rank,
                  reinterpret_cast<cudaStream_t>(stream_ptr));



    if constexpr (std::is_same_v<T, float>) {
      CHECK_CUBLAS_RET_WITH_EXCEPT(kernel_node_,
                                   cublasSgeam(blas_handle_, CUBLAS_OP_T, CUBLAS_OP_T, a_col_, a_row_, &alpha, r_addr,
                                               a_row_, &beta, r_addr, a_row_, a_addr, a_col_),
                                   "cublas transpose Fail");
    } else {
      CHECK_CUBLAS_RET_WITH_EXCEPT(kernel_node_,
                                   cublasDgeam(blas_handle_, CUBLAS_OP_T, CUBLAS_OP_T, a_col_, a_row_, &alpha, r_addr,
                                               a_row_, &beta, r_addr, a_row_, a_addr, a_col_),
                                   "cublas transpose Fail");
    }

    CHECK_CUDA_RET_WITH_EXCEPT(kernel_node_,
                               cudaMemcpyAsync(r_addr, a_addr, a_row_ * a_col_ * sizeof(T),
                                               cudaMemcpyDeviceToDevice,
                                               reinterpret_cast<cudaStream_t>(stream_ptr)),
                               "cudaMemcpyAsync failed");
    return true;
  }
  bool Init(const CNodePtr &kernel_node) override {
    kernel_node_ = kernel_node;
    blas_handle_ = device::gpu::GPUDeviceManager::GetInstance().GetCublasHandle();
    solver_handle_ = device::gpu::GPUDeviceManager::GetInstance().GetCusolverDnHandle();
    a_shape_ = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
    if (CHECK_NULL_INPUT(a_shape_)) {
      MS_LOG(WARNING) << "For 'QRGpuKernel', input is null.";
      InitSizeLists();
      return true;
    }
    if (a_shape_.size() != kAMatrixDimNum) {
      MS_LOG(EXCEPTION) << "the input A should be 2D, but got [" << a_shape_.size() << "] dimensions.";
    }
    a_row_ = a_shape_[kDim0];
    a_col_ = a_shape_[kDim1];

    q_shape_ = AnfAlgo::GetOutputInferShape(kernel_node, 0);
    if (q_shape_.size() != kAMatrixDimNum) {
      MS_LOG(EXCEPTION) << "the output Q should be 2D, but got [" << q_shape_.size() << "] dimensions.";
    }
    q_row_ = q_shape_[kDim0];
    q_col_ = q_shape_[kDim1];

    r_shape_ = AnfAlgo::GetOutputInferShape(kernel_node, 1);
    if (r_shape_.size() != kAMatrixDimNum) {
      MS_LOG(EXCEPTION) << "the output R should be 2D, but got [" << r_shape_.size() << "] dimensions.";
    }
    r_row_ = r_shape_[kDim0];
    r_col_ = r_shape_[kDim1];

    full_matrices_ = AnfAlgo::GetNodeAttr<bool>(kernel_node, FULL_MATRICES);

    InitSizeLists();
    return true;
  }

 protected:
  void InitSizeLists() override {
    size_t unit_size = sizeof(T);
    size_t a_size = a_row_ * a_col_ * unit_size;
    size_t q_size = q_row_ * q_col_ * unit_size;
    size_t r_size = r_row_ * r_col_ * unit_size;
    input_size_list_ = {a_size};
    output_size_list_ = {q_size, r_size};
    if (a_row_ >= a_col_ && full_matrices_) {
      workspace_size_list_.push_back(a_shape_.size() * sizeof(size_t));       // input shape
      workspace_size_list_.push_back(a_shape_.size() * sizeof(size_t));       // strides
      workspace_size_list_.push_back(a_shape_.size() * sizeof(int32_t) * 2);  // paddings
      workspace_size_list_.push_back(a_size);
    }
  }

 private:
  size_t a_row_{0};
  size_t a_col_{0};
  size_t q_row_{0};
  size_t q_col_{0};
  size_t r_row_{0};
  size_t r_col_{0};
  std::vector<size_t> a_shape_;
  std::vector<size_t> q_shape_;
  std::vector<size_t> r_shape_;
  bool full_matrices_{false};
  cublasHandle_t blas_handle_{nullptr};
  cusolverDnHandle_t solver_handle_{nullptr};
  std::vector<size_t> input_size_list_;
  std::vector<size_t> output_size_list_;
  std::vector<size_t> workspace_size_list_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_MATH_QR_GPU_KERNEL_H_
