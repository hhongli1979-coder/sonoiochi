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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_DYNAMIC_RANGE_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_DYNAMIC_RANGE_GPU_KERNEL_H_

#include <cuda_runtime.h>

#include <vector>

#include "backend/kernel_compiler/gpu/cuda_impl/dynamic_range_impl.cuh"
#include "backend/kernel_compiler/gpu/gpu_kernel.h"
#include "backend/kernel_compiler/gpu/gpu_kernel_factory.h"

namespace mindspore {
namespace kernel {
template <typename T>
class DynamicRangeGpuKernel : public GpuKernel {
 public:
  DynamicRangeGpuKernel() : output_shape_(0), max_output_size_(-1) {}
  ~DynamicRangeGpuKernel() = default;

  const std::vector<size_t> &GetInputSizeList() const override { return input_size_list_; }
  const std::vector<size_t> &GetOutputSizeList() const override { return output_size_list_; }
  const std::vector<size_t> &GetWorkspaceSizeList() const override { return workspace_size_list_; }

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    T *range_start = GetDeviceAddress<T>(inputs, 0);
    T *range_end = GetDeviceAddress<T>(inputs, 1);
    T *range_delta = GetDeviceAddress<T>(inputs, 2);
    T *output_device_address = GetDeviceAddress<T>(outputs, 0);
    int *output_shape_device_address = GetDeviceAddress<int>(workspace, 0);

    CalDynamicRange(range_start, range_end, range_delta, output_device_address, output_shape_device_address,
                    max_output_size_, reinterpret_cast<cudaStream_t>(stream_ptr));

    // use workspace [0] for shape, we know it's 1d, but if we don't know the
    // rank of output, then we have another problem that can't be solved by the
    // framework...
    CHECK_CUDA_RET_WITH_ERROR(cudaMemcpyAsync(&output_shape_, output_shape_device_address, sizeof(int32_t),
                                              cudaMemcpyDeviceToHost, reinterpret_cast<cudaStream_t>(stream_ptr)),
                              "Failed to copy gpu memory.");

    // this is just temporarily here, otherwise tests wont pass. framework
    // will call PostExecute() eventually and we can remove this from launch.
    PostExecute();

    return true;
  }

  //post execute
  void PostExecute() {
    std::vector<TypeId> types = {AnfAlgo::GetOutputInferDataType(c_node_ptr_, 0)};
    std::vector<std::vector<size_t>> shapes = {{(size_t)output_shape_}};
    AnfAlgo::SetOutputInferTypeAndShape(types, shapes, c_node_ptr_.get());
  }


  bool Init(const CNodePtr &kernel_node) override {
    size_t input_count = AnfAlgo::GetInputTensorNum(kernel_node);
    if (input_count != 3) {
      MS_LOG(ERROR) << input_count << " inputs were provided, but DynamicRangeGpuKernel expects 3.";
      return false;
    }

    max_output_size_ = GetAttr<int>(kernel_node, "max_output_size");

    c_node_ptr_ = kernel_node;

    InitSizeLists();

    return true;
  }

 protected:
  void InitSizeLists() override {
    input_size_list_.push_back(kInputSize * sizeof(T));
    output_size_list_.push_back(max_output_size_);

    // this op outputs a 1d tensor, this is enough space to hold the shape.
    workspace_size_list_.push_back(sizeof(int));
    return;
  }

 private:
  CNodePtr c_node_ptr_;
  int32_t output_shape_;
  int32_t max_output_size_;

  std::vector<size_t> input_size_list_;
  std::vector<size_t> output_size_list_;
  std::vector<size_t> workspace_size_list_;

  // there are 3 scalars as input
  const size_t kInputSize = 3;

};
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_DYNAMIC_RANGE_GPU_KERNEL_H_
