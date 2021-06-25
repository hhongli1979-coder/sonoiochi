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

#ifndef MINDSPORE_MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_ARRAYS_TENSOR_STRIDE_UPDATE_GPU_KERNEL_H_
#define MINDSPORE_MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_ARRAYS_TENSOR_STRIDE_UPDATE_GPU_KERNEL_H_

#include "backend/kernel_compiler/gpu/gpu_kernel.h"
#include "backend/kernel_compiler/gpu/gpu_kernel_factory.h"


namespace mindspore {
namespace kernel {
template <typename T>
class TensorCopySlicesGpuKernel : public GpuKernel {
 public:
  TensorCopySlicesGpuKernel() : copy_size_(0) {}
  ~TensorCopySlicesGpuKernel() {}

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    T *input_addr = GetDeviceAddress<T>(inputs, 0);
    T *update_addr = GetDeviceAddress<T>(inputs, 1);
    T *output_addr = GetDeviceAddress<T>(outputs, 0);

    if (inputs[1]->size != copy_size_) {
      MS_LOG(EXCEPTION) << "Invalid update size:" << inputs[1]->size << " copy_size_:" << copy_size_;
    }

    CHECK_CUDA_RET_WITH_EXCEPT(kernel_node_,
                               cudaMemcpyAsync(output_addr, input_addr, inputs[0]->size, cudaMemcpyDeviceToDevice,
                                               reinterpret_cast<cudaStream_t>(stream_ptr)),
                               "TensorCopySlices cudaMemcpyAsync outputs failed");
    auto total_copy_size = offsets_.size() * copy_size_;
    if (total_copy_size != inputs[1]->size) {
      MS_LOG(EXCEPTION) << "Invalid update size:" << inputs[1]->size << " except:" << total_copy_size;
    }
    for (auto &offset : offsets_) {
      CHECK_CUDA_RET_WITH_EXCEPT(kernel_node_,
                                 cudaMemcpyAsync(output_addr + offset, update_addr, inputs[1]->size,
                                                 cudaMemcpyDeviceToDevice, reinterpret_cast<cudaStream_t>(stream_ptr)),
                                 "TensorCopySlices cudaMemcpyAsync outputs failed");
      update_addr += copy_size_;
    }
    return true;
  }

  const std::vector<size_t> &GetInputSizeList() const override { return input_size_list_; }
  const std::vector<size_t> &GetOutputSizeList() const override { return output_size_list_; }
  const std::vector<size_t> &GetWorkspaceSizeList() const override { return workspace_size_list_; }

  bool Init(const CNodePtr &kernel_node) override {
    kernel_node_ = kernel_node;

    size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
    if (input_num != 2) {
      MS_LOG(ERROR) << "Input number is " << input_num << ", but TensorCopySlices needs 2 inputs.";
      return false;
    }

    size_t output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
    if (output_num != 1) {
      MS_LOG(ERROR) << "Output number is " << output_num << ", but TensorCopySlices has 1 output.";
      return false;
    }

    input_shapes_ = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
    update_shapes_ = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 1);
    output_shapes_ = AnfAlgo::GetOutputInferShape(kernel_node, 0);

    GetSize();
    InitSizeLists();

    auto begin = GetAttr<std::vector<int64_t>>(kernel_node, "begin");
    auto end = GetAttr<std::vector<int64_t>>(kernel_node, "end");
    auto strides = GetAttr<std::vector<int64_t>>(kernel_node, "strides");

    auto product_size = GetProductDimSize(begin, end, strides, input_shapes_);
    copy_size_ = GetContinuousMemorySize(product_size, input_shapes_, begin, end, strides);

    std::vector<std::vector<int64_t>> ranges;
    for (size_t i = 0; i < product_size; ++i) {
      ranges.emplace_back(Range(begin[i], end[i], strides[i]));
    }
    // the offset of device memory address.
    auto cartesian_product = Product(ranges);
    auto dim_offset = CalDimOffset(input_shapes_);
    offsets_ = CalOffsets(cartesian_product, dim_offset);
    if (offsets_.size() > 1) {
      MS_LOG(WARNING) << "Multiple segments of contiguous memory detected. "
                         "It may be more appropriate to use the P.TensorsScatterUpdate operator.";
    }
    return true;
  }

 protected:
  void GetSize() {
    input_size_ = sizeof(T);
    for (size_t i = 0; i < input_shapes_.size(); i++) {
      input_size_ *= input_shapes_[i];
    }

    update_size_ = sizeof(T);
    for (size_t i = 0; i < update_shapes_.size(); i++) {
      update_size_ *= update_shapes_[i];
    }
    output_size_ = sizeof(T);
    for (size_t i = 0; i < output_shapes_.size(); i++) {
      output_size_ *= output_shapes_[i];
    }
  }

  void InitSizeLists() override {
    input_size_list_.push_back(input_size_);
    input_size_list_.push_back(update_size_);
    output_size_list_.push_back(output_size_);
    return;
  }

  std::vector<int64_t> CalOffsets(const std::vector<std::vector<int64_t>> &cartesian_product,
                                  const std::vector<int64_t> &dim_offset) {
    std::vector<int64_t> offsets;
    for (auto &product : cartesian_product) {
      int64_t offset = 0;
      for (size_t i = 0; i < product.size(); ++i) {
        offset += product[i] * dim_offset[i];
      }
      offsets.push_back(offset);
    }
    return offsets;
  }

  std::vector<int64_t> CalDimOffset(const std::vector<size_t> &input_shape) {
    std::vector<int64_t> dim_offset;
    int64_t offset = 1;
    for (auto iter = input_shape.rbegin(); iter != input_shape.rend(); ++iter) {
      dim_offset.push_back(offset);
      offset = offset * (*iter);
    }
    std::reverse(dim_offset.begin(), dim_offset.end());
    return dim_offset;
  }

  // get need product dim size
  size_t GetProductDimSize(const std::vector<int64_t> &start, const std::vector<int64_t> &stop,
                           const std::vector<int64_t> &step, const std::vector<size_t> &input_shape) {
    std::vector<bool> continues(start.size(), false);
    auto len = start.size();
    for (size_t i = 0; i < len; ++i) {
      if (step[i] == 1 && stop[i] - start[i] == static_cast<int64_t>(input_shape[i])) {
        continues[i] = true;
      }
    }
    size_t continue_len = 0;
    for (auto iter = continues.rbegin(); iter != continues.rend(); ++iter) {
      if (*iter) {
        ++continue_len;
      } else {
        break;
      }
    }
    // If the last dimension is sliced, the memory is still continuous.
    return len - continue_len - 1;
  }

  size_t GetContinuousMemorySize(size_t product_size, const std::vector<size_t> &input_shape, const std::vector<int64_t> &start, const std::vector<int64_t> &stop,
                                 const std::vector<int64_t> &step) {
    int64_t size = std::accumulate(input_shape.rbegin(), input_shape.rend() - static_cast<int64_t>(product_size + 1), 1, std::multiplies<>());
    if (product_size < start.size() && step[product_size] == 1) {
      size *= (stop[product_size] - start[product_size]);
    }
    return size;
  }

  std::vector<std::vector<int64_t>> ProductTwo(const std::vector<int64_t> &set1,
                                               const std::vector<std::vector<int64_t>> &set2) {
    std::vector<std::vector<int64_t>> result(set1.size() * set2.size());
    for (size_t i = 0, j = set1.size(); i < result.size(); i++) {
      result[i] = set2.at(i/j);
      result[i].emplace_back(set1[i%j]);
    }
    return result;
  }

  std::vector<std::vector<int64_t>> Product(const std::vector<std::vector<int64_t>> &sets) {
    std::vector<std::vector<int64_t>> result(1, std::vector<int64_t>());
    for (auto &set : sets) {
      result = ProductTwo(set, result);
    }
    return result;
  }

  std::vector<int64_t> Range(int64_t start, int64_t stop, int64_t step) {
    if (start >= stop) {
      return {};
    }
    size_t len = (stop-start-1)/step+1;
    std::vector<int64_t> result(len);
    result[0] = start;
    for (size_t i = 1; i < len; ++i) {
      result[i] = result[i-1] + step;
    }
    return result;
  }

 private:
  std::vector<size_t> input_size_list_;
  std::vector<size_t> output_size_list_;
  std::vector<size_t> workspace_size_list_;

  std::vector<size_t> input_shapes_;
  std::vector<size_t> update_shapes_;
  std::vector<size_t> output_shapes_;

  std::vector<int64_t> dim_;
  std::vector<int64_t> slice_;

  size_t input_size_;
  size_t update_size_;
  size_t output_size_;

  std::vector<int64_t> offsets_;
  size_t copy_size_;
};
}  // namespace kernel
}  // namespace mindspore
#endif //MINDSPORE_MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_ARRAYS_TENSOR_STRIDE_UPDATE_GPU_KERNEL_H_
