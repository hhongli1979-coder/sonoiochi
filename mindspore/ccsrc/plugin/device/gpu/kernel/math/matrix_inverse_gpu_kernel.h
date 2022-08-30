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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_MATH_MATRIX_INVERSE_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_MATH_MATRIX_INVERSE_GPU_KERNEL_H_
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include <vector>
#include <string>
#include <type_traits>
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"
#include "plugin/device/gpu/kernel/kernel_constants.h"

namespace mindspore {
namespace kernel {
template <typename T>
class MatrixInverseGpuKernelMod : public DeprecatedNativeGpuKernelMod {
 public:
  MatrixInverseGpuKernelMod()
      : input_size_(0),
        adjoint_(false),
        is_null_input_(false),
        handle_cub(nullptr),
        handle_cus(nullptr),
        batch_size_(1),
        size_(1) {}
  ~MatrixInverseGpuKernelMod() override = default;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    if (is_null_input_) {
      return true;
    }

    T *input_addr = GetDeviceAddress<T>(inputs, 0);
    T *output_addr = GetDeviceAddress<T>(outputs, 0);
    auto compute_input_addr = GetDeviceAddress<T>(workspace, 0);
    int len = SizeToInt(size_);
    int batchsize = SizeToInt(batch_size_);
    if (len < 100 || batch_size_ > 1) {
      auto lu_batch_addr = GetDeviceAddress<T *>(workspace, 1);
      auto inv_batch_addr = GetDeviceAddress<T *>(workspace, 2);
      auto pivo_addr = GetDeviceAddress<int>(workspace, 3);
      auto info_addr = GetDeviceAddress<int>(workspace, 4);
      for (size_t i = 0; i < batch_size_; i++) {
        lu_addr_[i] = compute_input_addr + i * len * len;
        inv_addr_[i] = output_addr + i * len * len;
      }
      CHECK_CUBLAS_RET_WITH_ERROR(cublasSetStream(handle_cub, reinterpret_cast<cudaStream_t>(stream_ptr)),
                                  "cublasSetStream failed");

      CHECK_CUDA_RET_WITH_ERROR(kernel_node_,
                                cudaMemcpyAsync(compute_input_addr, input_addr, input_size_, cudaMemcpyDeviceToDevice,
                                                reinterpret_cast<cudaStream_t>(stream_ptr)),
                                "cuda memcopy Fail");
      CHECK_CUDA_RET_WITH_ERROR(kernel_node_,
                                cudaMemcpyAsync(lu_batch_addr, lu_addr_.data(), sizeof(T *) * batch_size_,
                                                cudaMemcpyHostToDevice, reinterpret_cast<cudaStream_t>(stream_ptr)),
                                "cuda memcopy Fail");
      CHECK_CUDA_RET_WITH_ERROR(kernel_node_,
                                cudaMemcpyAsync(inv_batch_addr, inv_addr_.data(), sizeof(T *) * batch_size_,
                                                cudaMemcpyHostToDevice, reinterpret_cast<cudaStream_t>(stream_ptr)),
                                "cuda memcopy Fail");
      if (std::is_same<T, float>::value) {
        CHECK_CUBLAS_RET_WITH_EXCEPT(kernel_node_,
                                     cublasSgetrfBatched(handle_cub, len, reinterpret_cast<float **>(lu_batch_addr),
                                                         len, pivo_addr, info_addr, batchsize),
                                     "cublas trsm batched Fail");
        CHECK_CUBLAS_RET_WITH_EXCEPT(
          kernel_node_,
          cublasSgetriBatched(handle_cub, len, reinterpret_cast<float **>(lu_batch_addr), len, pivo_addr,
                              reinterpret_cast<float **>(inv_batch_addr), len, info_addr, batchsize),
          "cublas trsm batched Fail");
      } else if (std::is_same<T, double>::value) {
        CHECK_CUBLAS_RET_WITH_EXCEPT(kernel_node_,
                                     cublasDgetrfBatched(handle_cub, len, reinterpret_cast<double **>(lu_batch_addr),
                                                         len, pivo_addr, info_addr, batchsize),
                                     "cublas trsm batched Fail");
        CHECK_CUBLAS_RET_WITH_EXCEPT(
          kernel_node_,
          cublasDgetriBatched(handle_cub, len, reinterpret_cast<double **>(lu_batch_addr), len, pivo_addr,
                              reinterpret_cast<double **>(inv_batch_addr), len, info_addr, batchsize),
          "cublas trsm batched Fail");
      } else if (std::is_same<T, cuComplex>::value) {
        CHECK_CUBLAS_RET_WITH_EXCEPT(kernel_node_,
                                     cublasCgetrfBatched(handle_cub, len, reinterpret_cast<cuComplex **>(lu_batch_addr),
                                                         len, pivo_addr, info_addr, batchsize),
                                     "cublas trsm batched Fail");
        CHECK_CUBLAS_RET_WITH_EXCEPT(
          kernel_node_,
          cublasCgetriBatched(handle_cub, len, reinterpret_cast<cuComplex **>(lu_batch_addr), len, pivo_addr,
                              reinterpret_cast<cuComplex **>(inv_batch_addr), len, info_addr, batchsize),
          "cublas trsm batched Fail");
      } else if (std::is_same<T, cuDoubleComplex>::value) {
        CHECK_CUBLAS_RET_WITH_EXCEPT(
          kernel_node_,
          cublasZgetrfBatched(handle_cub, len, reinterpret_cast<cuDoubleComplex **>(lu_batch_addr), len, pivo_addr,
                              info_addr, batchsize),
          "cublas trsm batched Fail");
        CHECK_CUBLAS_RET_WITH_EXCEPT(
          kernel_node_,
          cublasZgetriBatched(handle_cub, len, reinterpret_cast<cuDoubleComplex **>(lu_batch_addr), len, pivo_addr,
                              reinterpret_cast<cuDoubleComplex **>(inv_batch_addr), len, info_addr, batchsize),
          "cublas trsm batched Fail");
      } else {
        MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the data type entered must be float or double.";
      }
    } else {
      CHECK_CUSOLVER_RET_WITH_ERROR(cusolverDnSetStream(handle_cus, reinterpret_cast<cudaStream_t>(stream_ptr)),
                                    "cusolverDnSetStream failed");
      int *info_output_addr = GetDeviceAddress<int>(workspace, 5);
      if constexpr (std::is_same_v<T, cuComplex>) {
        for (int i = 0; i < len; ++i) {
          di_addr_[i * len + i] = make_cuComplex(1.0, 0.0);
        }
      } else if constexpr (std::is_same_v<T, cuDoubleComplex>) {
        for (int i = 0; i < len; ++i) {
          di_addr_[i * len + i] = make_cuDoubleComplex(1.0, 0.0);
        }
      } else {
        for (int i = 0; i < len; ++i) {
          di_addr_[i * len + i] = 1.0;
        }
      }
      int lwork = 0;
      T *d_work = nullptr;
      cudaMemcpyAsync(compute_input_addr, di_addr_.data(), input_size_, cudaMemcpyHostToDevice,
                      reinterpret_cast<cudaStream_t>(stream_ptr));
      cudaMemcpyAsync(output_addr, compute_input_addr, input_size_, cudaMemcpyDeviceToDevice,
                      reinterpret_cast<cudaStream_t>(stream_ptr));
      if constexpr (std::is_same_v<T, float>) {
        cusolverDnSgetrf_bufferSize(handle_cus, len, len, input_addr, len, &lwork);
        d_work =
          reinterpret_cast<T *>(device::gpu::GPUMemoryAllocator::GetInstance().AllocTensorMem(sizeof(T) * lwork));
        cusolverDnSgetrf(handle_cus, len, len, input_addr, len, d_work, NULL, info_output_addr);
        cusolverDnSgetrs(handle_cus, CUBLAS_OP_N, len, len, input_addr, len, NULL, output_addr, len, info_output_addr);
      } else if constexpr (std::is_same_v<T, double>) {
        cusolverDnDgetrf_bufferSize(handle_cus, len, len, input_addr, len, &lwork);
        d_work =
          reinterpret_cast<T *>(device::gpu::GPUMemoryAllocator::GetInstance().AllocTensorMem(sizeof(T) * lwork));
        cusolverDnDgetrf(handle_cus, len, len, input_addr, len, d_work, NULL, info_output_addr);
        cusolverDnDgetrs(handle_cus, CUBLAS_OP_N, len, len, input_addr, len, NULL, output_addr, len, info_output_addr);
      } else if constexpr (std::is_same_v<T, cuComplex>) {
        cusolverDnCgetrf_bufferSize(handle_cus, len, len, input_addr, len, &lwork);
        d_work =
          reinterpret_cast<T *>(device::gpu::GPUMemoryAllocator::GetInstance().AllocTensorMem(sizeof(T) * lwork));
        cusolverDnCgetrf(handle_cus, len, len, input_addr, len, d_work, NULL, info_output_addr);
        cusolverDnCgetrs(handle_cus, CUBLAS_OP_N, len, len, input_addr, len, NULL, output_addr, len, info_output_addr);
      } else if constexpr (std::is_same_v<T, cuDoubleComplex>) {
        cusolverDnZgetrf_bufferSize(handle_cus, len, len, input_addr, len, &lwork);
        d_work =
          reinterpret_cast<T *>(device::gpu::GPUMemoryAllocator::GetInstance().AllocTensorMem(sizeof(T) * lwork));
        cusolverDnZgetrf(handle_cus, len, len, input_addr, len, d_work, NULL, info_output_addr);
        cusolverDnZgetrs(handle_cus, CUBLAS_OP_N, len, len, input_addr, len, NULL, output_addr, len, info_output_addr);
      } else {
        MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the data type entered must be float or double.";
      }
    }
    return true;
  }

  bool Init(const CNodePtr &kernel_node) override {
    kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
    kernel_node_ = kernel_node;
    handle_cub = device::gpu::GPUDeviceManager::GetInstance().GetCublasHandle();
    handle_cus = device::gpu::GPUDeviceManager::GetInstance().GetCusolverDnHandle();
    auto shape_signed = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
    if (IsDynamic(shape_signed)) {
      return true;
    }
    auto input_shape = Convert2SizeTClipNeg(shape_signed);
    is_null_input_ = CHECK_SHAPE_NULL(input_shape, kernel_name_, "input");
    if (is_null_input_) {
      InitSizeLists();
      return true;
    }
    if (input_shape.size() < 2) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the dimension of input cannot be less than 2, but got "
                        << input_shape.size();
    }
    size_t last_index = input_shape.size() - 1;
    if (input_shape[last_index] != input_shape[last_index - 1]) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the last two dimensions of the input matrix should be equal, "
                        << "but got one: " << input_shape[last_index] << ", another: " << input_shape[last_index - 1];
    }
    size_ = input_shape[last_index];
    for (size_t i = 0; i < last_index - 1; i++) {
      batch_size_ *= input_shape[i];
    }

    input_size_ = sizeof(T);
    for (auto dim : input_shape) {
      input_size_ *= dim;
    }
    adjoint_ = GetAttr<bool>(kernel_node, "adjoint");
    lu_addr_.resize(batch_size_);
    inv_addr_.resize(batch_size_);
    di_addr_.resize(input_size_);
    InitSizeLists();
    return true;
  }

 protected:
  void InitSizeLists() override {
    input_size_list_.emplace_back(input_size_);
    output_size_list_.emplace_back(input_size_);
    workspace_size_list_.emplace_back(input_size_);
    size_t lu_size = batch_size_ * sizeof(T *);
    workspace_size_list_.emplace_back(lu_size);
    size_t inv_size = batch_size_ * sizeof(T *);
    workspace_size_list_.emplace_back(inv_size);
    size_t pivo_size = batch_size_ * size_ * sizeof(int);
    workspace_size_list_.emplace_back(pivo_size);
    size_t info_size = batch_size_ * sizeof(int);
    workspace_size_list_.emplace_back(info_size);
    workspace_size_list_.emplace_back(sizeof(int));
  }

 private:
  size_t input_size_;
  bool adjoint_;
  bool is_null_input_;
  cublasHandle_t handle_cub;
  cusolverDnHandle_t handle_cus;
  size_t batch_size_;
  size_t size_;
  std::vector<T *> lu_addr_;
  std::vector<T *> inv_addr_;
  std::vector<T> di_addr_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_MATH_MATRIX_INVERSE_GPU_KERNEL_H_
