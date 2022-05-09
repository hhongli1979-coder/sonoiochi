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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_SPARSE_COO2CSR_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_SPARSE_COO2CSR_GPU_KERNEL_H_

#include <cuda_runtime_api.h>
#include <cusparse.h>
#include <vector>
#include "include/common/utils/anfalgo.h"
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/gathernd.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/dense_to_csr_sparse_matrix_gpu_kernel.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/cast_impl.cuh"

namespace mindspore {
namespace kernel {
template <typename T>
class COO2CSRKernelMod : public DeprecatedNativeGpuKernelMod {
 public:
  COO2CSRKernelMod() {
    ResetResource();
    handle_ = device::gpu::GPUDeviceManager::GetInstance().GetCuSparseHandle();
  }
  ~COO2CSRKernelMod() override = default;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    stream_ptr_ = stream_ptr;
    T *coo_row_indices = GetDeviceAddress<T>(inputs, 0);
    T *csr_row_ptrs = GetDeviceAddress<T>(outputs, 0);
    // row pointers need to be set to zero to avoid any blank rows.
    CHECK_CUDA_RET_WITH_EXCEPT(
      kernel_node_,
      cudaMemsetAsync(csr_row_ptrs, 0, sizeof(T) * row_pointers_size_, reinterpret_cast<cudaStream_t>(stream_ptr)),
      "cudaMemset failed in DenseToCSRSparseMatrixKernelMod::Launch.");

    int32_t *casted_int32_input = GetDeviceAddress<int32_t>(workspace, 0);
    int32_t *casted_int32_output = GetDeviceAddress<int32_t>(workspace, 1);
    Cast(row_indices_size_, coo_row_indices, casted_int32_input, reinterpret_cast<cudaStream_t>(stream_ptr));
    cusparseXcoo2csr(handle_, casted_int32_input, row_indices_size_, height_, casted_int32_output,
                     CUSPARSE_INDEX_BASE_ZERO);
    Cast(row_pointers_size_, casted_int32_output, csr_row_ptrs, reinterpret_cast<cudaStream_t>(stream_ptr));
    return true;
  }

  bool Init(const CNodePtr &kernel_node) override {
    auto kernel_name = common::AnfAlgo::GetCNodeName(kernel_node);
    kernel_node_ = kernel_node;
    input_shapes_ = AnfAlgo::GetInputDeviceShapeAdaptively(kernel_node, 0);
    output_shapes_ = AnfAlgo::GetOutputDeviceShapeAdaptively(kernel_node, 0);
    auto prim = common::AnfAlgo::GetCNodePrimitive(kernel_node);
    MS_EXCEPTION_IF_NULL(prim);
    height_ = GetAttr<int64_t>(kernel_node, "height");
    row_indices_size_ = input_shapes_[kIndex0];
    row_pointers_size_ = height_ + 1;
    InitSizeLists();
    is_need_retrieve_output_shape_ = true;
    return true;
  }

  void ResetResource() noexcept override {
    row_indices_size_ = 0;
    row_pointers_size_ = 0;
    height_ = 0;
    stream_ptr_ = nullptr;
    is_null_input_ = false;
    input_size_list_.clear();
    output_size_list_.clear();
    workspace_size_list_.clear();
  }

 protected:
  void InitSizeLists() override {
    input_size_list_.push_back(common::AnfAlgo::TensorSizeInByte<T>(input_shapes_));
    output_size_list_.push_back(common::AnfAlgo::TensorSizeInByte<T>(output_shapes_));
    workspace_size_list_.push_back(sizeof(int32_t) * row_indices_size_);
    workspace_size_list_.push_back(sizeof(int32_t) * row_pointers_size_);
  }

  void SyncData() override {
    CHECK_CUDA_RET_WITH_EXCEPT(kernel_node_, cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream_ptr_)),
                               "cudaStreamSynchronized failed");
    std::vector<std::vector<size_t>> output_shape = {{static_cast<size_t>(row_pointers_size_)}};
    std::vector<TypeId> output_type = {common::AnfAlgo::GetOutputInferDataType(kernel_node_.lock(), 0)};
    common::AnfAlgo::SetOutputInferTypeAndShape(output_type, output_shape, kernel_node_.lock().get());
  }

 private:
  void *stream_ptr_;
  cusparseHandle_t handle_{nullptr};
  std::vector<size_t> input_shapes_;
  std::vector<size_t> output_shapes_;
  int64_t row_indices_size_;
  int64_t row_pointers_size_;
  int64_t height_;
  bool is_null_input_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_SPARSE_COO2CSR_GPU_KERNEL_H_
