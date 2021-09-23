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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_MATH_TENSOR_ADD_V2_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_MATH_TENSOR_ADD_V2_GPU_KERNEL_H_

#include <memory>
#include <vector>
#include <map>
#include <string>
#include "backend/kernel_compiler/gpu/gpu_kernel.h"
#include "backend/kernel_compiler/gpu/gpu_kernel_factory.h"
#include "backend/kernel_compiler/gpu/cuda_impl/tensor_prod_impl.cuh"
namespace mindspore {
namespace kernel {
template <typename T>
class TensorProdGpuKernel : public GpuKernel {
 public:
  TensorProdGpuKernel() : input_num_(1), output_num_(1), f_num_(1), b_num_(1), a_num_(0), axis_(0) {}
  ~TensorProdGpuKernel() override = default;

  bool Init(const CNodePtr &kernel_node) override {
    auto input_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
    int64_t axis_ = GetAttr<int64_t>(kernel_node, "axis");
    if (axis_ < 0){
    int n = SizeToInt(input_shape.size()) + axis_;
    axis_ = n;}
    a_num_ = input_shape[axis_];
    for (size_t i = 0; i < input_shape.size(); i++) {
      input_num_ *= input_shape[i];
      if (int(i) != axis_){
        output_num_ *= input_shape[i];
      }
      if (int(i) < axis_) {
        f_num_ *= input_shape[i];
      }
      else if (int(i) > axis_){
        b_num_ *= input_shape[i];
      }
    }

    InitSizeLists();
    return true;
  }

  const std::vector<size_t> &GetInputSizeList() const override { return input_size_list_; }
  const std::vector<size_t> &GetOutputSizeList() const override { return output_size_list_; }
  const std::vector<size_t> &GetWorkspaceSizeList() const override { return workspace_size_list_; }

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    T *x = GetDeviceAddress<T>(inputs, 0);
    T *y = GetDeviceAddress<T>(outputs, 0);

    TensorProd(f_num_, b_num_, a_num_, x, y, reinterpret_cast<cudaStream_t>(stream_ptr));
    return true;
  }

 protected:
  void InitSizeLists() override {
    input_size_list_.push_back(input_num_ * sizeof(T));
    output_size_list_.push_back(output_num_ * sizeof(T));
  }

 private:
  size_t input_num_;
  size_t output_num_;
  size_t f_num_;
  size_t b_num_;
  size_t a_num_;
  size_t axis_;
  std::vector<size_t> input_size_list_;
  std::vector<size_t> output_size_list_;
  std::vector<size_t> workspace_size_list_;
};
}  // namespace kernel
}  // namespace mindspore

#endif