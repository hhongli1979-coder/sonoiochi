/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_TOPK_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_TOPK_H_

#include <vector>
#include "backend/kernel_compiler/gpu/gpu_kernel.h"
#include "backend/kernel_compiler/gpu/gpu_kernel_factory.h"
#include "backend/kernel_compiler/gpu/cuda_impl/tile_impl.cuh"

namespace mindspore {
namespace kernel {
template <typename T>
class TileGpuKernel : public GpuKernel {
 public:
  TileGpuKernel()
      : init_(false),
        elem_num_(0),
        input_dims_device_(nullptr),
        input_block_device_(nullptr),
        output_dims_device_(nullptr),
        output_block_device_(nullptr) {}
  ~TileGpuKernel() { DestroyResource(); }

  const std::vector<size_t> &GetInputSizeList() const override { return input_size_list_; }
  const std::vector<size_t> &GetOutputSizeList() const override { return output_size_list_; }
  const std::vector<size_t> &GetWorkspaceSizeList() const override { return workspace_size_list_; }

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    T *input_addr = GetDeviceAddress<T>(inputs, 0);
    T *output_addr = GetDeviceAddress<T>(outputs, 0);

    if (!init_) {
      CHECK_CUDA_RET_WITH_EXCEPT(
        cudaMemcpyAsync(input_dims_device_, &input_dims_[0], input_dims_.size() * sizeof(size_t),
                        cudaMemcpyHostToDevice, reinterpret_cast<cudaStream_t>(stream_ptr)),
        "cudaMemcpyAsync failed.");
      CHECK_CUDA_RET_WITH_EXCEPT(
        cudaMemcpyAsync(input_block_device_, &input_block_[0], input_block_.size() * sizeof(size_t),
                        cudaMemcpyHostToDevice, reinterpret_cast<cudaStream_t>(stream_ptr)),
        "cudaMemcpyAsync failed.");
      CHECK_CUDA_RET_WITH_EXCEPT(
        cudaMemcpyAsync(output_dims_device_, &output_dims_[0], output_dims_.size() * sizeof(size_t),
                        cudaMemcpyHostToDevice, reinterpret_cast<cudaStream_t>(stream_ptr)),
        "cudaMemcpyAsync failed.");
      CHECK_CUDA_RET_WITH_EXCEPT(
        cudaMemcpyAsync(output_block_device_, &output_block_[0], output_block_.size() * sizeof(size_t),
                        cudaMemcpyHostToDevice, reinterpret_cast<cudaStream_t>(stream_ptr)),
        "cudaMemcpyAsync failed.");
      init_ = true;
    }

    Tile(elem_num_, output_dims_.size(), reinterpret_cast<size_t *>(input_dims_device_),
         reinterpret_cast<size_t *>(input_block_device_), reinterpret_cast<size_t *>(output_dims_device_),
         reinterpret_cast<size_t *>(output_block_device_), input_addr, output_addr,
         reinterpret_cast<cudaStream_t>(stream_ptr));
    return true;
  }

  bool Init(const CNodePtr &kernel_node) override {
    input_dims_ = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
    output_dims_ = AnfAlgo::GetOutputInferShape(kernel_node, 0);
    CalcBlock();

    input_dims_device_ =
      device::gpu::GPUMemoryAllocator::GetInstance().AllocTensorMem(input_dims_.size() * sizeof(size_t));
    input_block_device_ =
      device::gpu::GPUMemoryAllocator::GetInstance().AllocTensorMem(input_block_.size() * sizeof(size_t));
    output_dims_device_ =
      device::gpu::GPUMemoryAllocator::GetInstance().AllocTensorMem(output_dims_.size() * sizeof(size_t));
    output_block_device_ =
      device::gpu::GPUMemoryAllocator::GetInstance().AllocTensorMem(output_block_.size() * sizeof(size_t));

    InitSizeLists();
    return true;
  }

 private:
  void InitSizeLists() override {
    size_t input_size_in_bytes = sizeof(T);
    for (size_t i = 0; i < input_dims_.size(); i++) {
      input_size_in_bytes *= input_dims_[i];
    }

    elem_num_ = 1;
    for (size_t k = 0; k < output_dims_.size(); k++) {
      elem_num_ *= output_dims_[k];
    }
    size_t output_size_in_bytes = elem_num_ * sizeof(T);

    input_size_list_.push_back(input_size_in_bytes);
    output_size_list_.push_back(output_size_in_bytes);
  }

  void CalcBlock() {
    size_t b1 = 1;
    input_block_.resize(input_dims_.size());
    for (int i = input_dims_.size() - 1; i >= 0; --i) {
      input_block_[i] = b1;
      b1 *= input_dims_[i];
    }

    size_t b2 = 1;
    output_block_.resize(output_dims_.size());
    for (int j = output_dims_.size() - 1; j >= 0; --j) {
      output_block_[j] = b2;
      b2 *= output_dims_[j];
    }
  }

  void DestroyResource() {
    device::gpu::GPUMemoryAllocator::GetInstance().FreeTensorMem(output_block_device_);
    device::gpu::GPUMemoryAllocator::GetInstance().FreeTensorMem(output_dims_device_);
    device::gpu::GPUMemoryAllocator::GetInstance().FreeTensorMem(input_block_device_);
    device::gpu::GPUMemoryAllocator::GetInstance().FreeTensorMem(input_dims_device_);
  }

  bool init_;
  size_t elem_num_;
  void *input_dims_device_;
  void *input_block_device_;
  void *output_dims_device_;
  void *output_block_device_;

  std::vector<size_t> input_dims_;
  std::vector<size_t> output_dims_;
  std::vector<size_t> input_block_;
  std::vector<size_t> output_block_;

  std::vector<size_t> input_size_list_;
  std::vector<size_t> output_size_list_;
  std::vector<size_t> workspace_size_list_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // TileGpuKernel
