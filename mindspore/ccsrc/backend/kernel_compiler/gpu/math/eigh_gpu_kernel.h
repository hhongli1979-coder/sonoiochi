/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_MATH_EIGH_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_MATH_EIGH_GPU_KERNEL_H_

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <memory>
#include <vector>
#include <map>
#include <string>
#include <cusolverDn.h>
#include "backend/kernel_compiler/gpu/gpu_kernel.h"
#include "backend/kernel_compiler/gpu/gpu_kernel_factory.h"

namespace mindspore {
namespace kernel {
template <typename T>
class EighGpuKernel : public GpuKernel {
 public:
  EighGpuKernel() : m_(1), sort_eig_(1), tol_(0), use_low_(true) {}
  ~EighGpuKernel() override = default;

  bool Init(const CNodePtr &kernel_node) override {
    handle_ = device::gpu::GPUDeviceManager::GetInstance().GetCusolverDnHandle();
    cusolverDnCreateSyevjInfo(&syevj_params_);
    cusolverDnXsyevjSetTolerance(syevj_params_, tol_);
    cusolverDnXsyevjSetMaxSweeps(syevj_params_, 100);
    cusolverDnXsyevjSetSortEig(syevj_params_, sort_eig_);

    auto input_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
    string uplo_input = GetAttr<string>(kernel_node, "UPLO");

    if (uplo_input == "U") {
      use_low_ = false;
    }

    if (input_shape.size() >= 3) {
      batch_size_ = input_shape[0];
      lda_ = input_shape[input_shape.size() - 2];
      m_ = input_shape[input_shape.size() - 1];
    } else {
      batch_size_ = 1;
      lda_ = input_shape[0];
      m_ = input_shape[1];
    }

    InitSizeLists();
    return true;
  }

  const std::vector<size_t> &GetInputSizeList() const override { return input_size_list_; }
  const std::vector<size_t> &GetOutputSizeList() const override { return output_size_list_; }
  const std::vector<size_t> &GetWorkspaceSizeList() const override { return workspace_size_list_; }

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    auto A = GetDeviceAddress<float>(inputs, 0);
    auto W = GetDeviceAddress<float>(outputs, 0);
    auto V = GetDeviceAddress<float>(outputs, 1);
    auto d_W = GetDeviceAddress<float>(workspace, 0);
    auto d_A = GetDeviceAddress<float>(workspace, 1);
    auto d_info = GetDeviceAddress<int>(workspace, 2);
    auto d_work = GetDeviceAddress<float>(workspace, 3);

    cusolverEigMode_t jobz = CUSOLVER_EIG_MODE_VECTOR;
    uplo_ = CUBLAS_FILL_MODE_LOWER;

    if (!use_low_) {
      uplo_ = CUBLAS_FILL_MODE_UPPER;
    }

    cudaMemcpyAsync(d_A, A, sizeof(float) * lda_ * m_ * batch_size_, cudaMemcpyDeviceToDevice,
                    reinterpret_cast<cudaStream_t>(stream_ptr));

    cusolverDnSsyevjBatched_bufferSize(handle_, jobz, uplo_, m_, d_A, lda_, d_W, &lwork_, syevj_params_, batch_size_);

    cusolverDnSsyevjBatched(handle_, jobz, uplo_, m_, d_A, lda_, d_W, d_work, lwork_, d_info, syevj_params_,
                            batch_size_);
    cudaMemcpyAsync(W, d_W, sizeof(float) * m_ * batch_size_, cudaMemcpyDeviceToDevice,
                    reinterpret_cast<cudaStream_t>(stream_ptr));
    cudaMemcpyAsync(V, d_A, sizeof(float) * lda_ * m_ * batch_size_, cudaMemcpyDeviceToDevice,
                    reinterpret_cast<cudaStream_t>(stream_ptr));

    return true;
  }

 protected:
  void InitSizeLists() override {
    input_size_list_.push_back(m_ * lda_ * batch_size_ * sizeof(float));
    output_size_list_.push_back(m_ * batch_size_ * sizeof(float));
    output_size_list_.push_back(m_ * lda_ * batch_size_ * sizeof(float));
    workspace_size_list_.push_back(m_ * batch_size_ * sizeof(float));
    workspace_size_list_.push_back(m_ * lda_ * batch_size_ * sizeof(float));
    workspace_size_list_.push_back(batch_size_ * sizeof(int));
    workspace_size_list_.push_back(256 * sizeof(float));
  }

 private:
  int m_;
  size_t sort_eig_;
  size_t tol_;
  bool use_low_;
  int lda_;
  int lwork_;
  int batch_size_;
  cusolverDnHandle_t handle_;
  cublasFillMode_t uplo_;
  cudaStream_t stream_;
  syevjInfo_t syevj_params_;
  std::vector<size_t> input_size_list_;
  std::vector<size_t> output_size_list_;
  std::vector<size_t> workspace_size_list_;
};
}  // namespace kernel
}  // namespace mindspore

#endif
