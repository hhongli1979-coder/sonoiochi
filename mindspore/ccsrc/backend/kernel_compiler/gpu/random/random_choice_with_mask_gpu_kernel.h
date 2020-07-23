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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_RANDOM_RANDOM_CHOICE_WITH_MASK_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_RANDOM_RANDOM_CHOICE_WITH_MASK_GPU_KERNEL_H_

#include <vector>
#include "backend/kernel_compiler/gpu/gpu_kernel.h"
#include "backend/kernel_compiler/gpu/gpu_kernel_factory.h"
#include "backend/kernel_compiler/gpu/cuda_impl/random_choice_with_mask_impl.cuh"

namespace mindspore {
namespace kernel {
template <typename T, typename S>
class RandomChoiceWithMaskGpuKernel : public GpuKernel {
 public:
  RandomChoiceWithMaskGpuKernel()
      : input_shape_size_(0),
        seedc_(0),
        input_size_(1),
        count_(0),
        output_size_(0),
        ceil_power2_(0),
        use_shared_mem(true) {}
  ~RandomChoiceWithMaskGpuKernel() override = default;

  const std::vector<size_t> &GetInputSizeList() const override { return input_size_list_; }
  const std::vector<size_t> &GetOutputSizeList() const override { return output_size_list_; }
  const std::vector<size_t> &GetWorkspaceSizeList() const override { return workspace_size_list_; }

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspaces,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    T *input = GetDeviceAddress<T>(inputs, 0);
    S *output_index = GetDeviceAddress<S>(outputs, 0);
    T *output_mask = GetDeviceAddress<T>(outputs, 1);
    S *index_buff = GetDeviceAddress<S>(workspaces, 0);
    T *mask_buff = nullptr;
    S *index_rank_buff = nullptr;
    if (use_shared_mem == false) {
      mask_buff = GetDeviceAddress<T>(workspaces, 1);
      index_rank_buff = GetDeviceAddress<S>(workspaces, 2);
    }
    CalRandomChoiceWithMask(input_size_, input_shape_size_, input_shape_5D_[0], input_shape_5D_[1], input_shape_5D_[2],
                            input_shape_5D_[3], input_shape_5D_[4], seedc_, count_, input, output_index, output_mask,
                            index_buff, mask_buff, index_rank_buff, reinterpret_cast<cudaStream_t>(stream_ptr));
    return true;
  }

  bool Init(const CNodePtr &kernel_node) override {
    size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
    if (input_num != 1) {
      MS_LOG(ERROR) << "Input number is " << input_num << ", but RandomChoiceWithMask needs 1 input.";
      return false;
    }
    size_t output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
    if (output_num != 2) {
      MS_LOG(ERROR) << "Output number is " << output_num << ", but RandomChoiceWithMask has 2 outputs.";
      return false;
    }
    auto input_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
    input_shape_size_ = input_shape.size();
    if (input_shape_size_ < 1 || input_shape_size_ > 5) {
      MS_LOG(ERROR) << "Input is " << input_shape_size_
                    << "-D, but RandomChoiceWithMask supports only 1-D to 5-D inputs.";
      return false;
    }
    // convert size_t to int
    for (auto i = 0; i < input_shape_size_; i++) {
      input_shape_5D_.push_back(input_shape[i]);
    }
    // convert shape to 5D
    while (input_shape_5D_.size() != 5) {
      input_shape_5D_.insert(input_shape_5D_.begin(), 1);
    }
    // init seedc_
    int seed = GetAttr<int>(kernel_node, "seed");
    int seed2 = GetAttr<int>(kernel_node, "seed2");
    seedc_ = seed * 10 + seed2;
    // init memory
    for (size_t i = 0; i < input_shape.size(); i++) {
      input_size_ *= input_shape[i];
    }
    count_ = GetAttr<int>(kernel_node, "count");
    output_size_ = count_ * input_shape_size_;
    // number of allinput to ceil power2 -- later run in 1 block
    ceil_power2_ = RCWM_RoundUpPower2(input_size_);
    size_t buffer_size = ceil_power2_ * (sizeof(S) + sizeof(T));
    if (buffer_size > SHARED_MEM_PER_BLOCK) {
      use_shared_mem = false;
      MS_LOG(WARNING) << "CUDA share memory not enough, sort with RAM";
    }
    InitSizeLists();
    return true;
  }

 protected:
  void InitSizeLists() override {
    input_size_list_.push_back(input_size_ * sizeof(T));
    //***********commented for test
    // output_size_list_.push_back(output_size_ * sizeof(S));
    // output_size_list_.push_back(count_ * sizeof(T));
    //***********
    output_size_list_.push_back(input_size_ * input_shape_size_ * sizeof(S));
    output_size_list_.push_back(input_size_ * sizeof(T));
    // tmp index addr
    workspace_size_list_.push_back(input_size_ * input_shape_size_ * sizeof(S));
    if (use_shared_mem == false) {
      // tmp mask addr
      workspace_size_list_.push_back(ceil_power2_ * sizeof(T));
      // tmp index rank addr
      workspace_size_list_.push_back(ceil_power2_ * sizeof(S));
    }
  }

 private:
  int input_shape_size_;
  int seedc_;
  int input_size_;
  int count_;
  int output_size_;
  int ceil_power2_;
  bool use_shared_mem;
  std::vector<int> input_shape_5D_;
  std::vector<size_t> input_size_list_;
  std::vector<size_t> output_size_list_;
  std::vector<size_t> workspace_size_list_;
};
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_RANDOM_RANDOM_CHOICE_WITH_MASK_GPU_KERNEL_H_
