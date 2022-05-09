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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_ARRAYS_COALESCE_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_ARRAYS_COALESCE_GPU_KERNEL_H_

#include <vector>
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/unique_impl.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/coalesce_impl.cuh"
namespace mindspore {
namespace kernel {
template <typename T, typename S, typename V>
class CoalesceGpuKernelMod : public DeprecatedNativeGpuKernelMod {
 public:
  CoalesceGpuKernelMod() { ResetResource(); }
  ~CoalesceGpuKernelMod() override = default;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    if (is_null_input_) {
      return true;
    }
    T *input_indices = GetDeviceAddress<T>(inputs, 0);
    S *input_values = GetDeviceAddress<S>(inputs, 1);
    V *input_shape = GetDeviceAddress<V>(inputs, 2);

    T *output_indices = GetDeviceAddress<T>(outputs, 0);
    S *output_values = GetDeviceAddress<S>(outputs, 1);
    V *output_shape = GetDeviceAddress<V>(outputs, 2);

    T *flatten_indices = GetDeviceAddress<T>(workspace, 0);
    T *flatten_input_index = GetDeviceAddress<T>(workspace, 1);
    T *flatten_sorted_index = GetDeviceAddress<T>(workspace, 2);
    T *unique_indices = GetDeviceAddress<T>(workspace, 3);
    T *idx = GetDeviceAddress<T>(workspace, 4);

    stream_ptr_ = stream_ptr;
    // flatten 2-d indices to 1-d
    FlattenIndices(input_indices, flatten_indices, input_shape, num_indices_,
                   reinterpret_cast<cudaStream_t>(stream_ptr_));
    // unique indices
    post_output_size_ = CalUnique(flatten_indices, num_indices_, flatten_input_index, flatten_sorted_index,
                                  unique_indices, idx, reinterpret_cast<cudaStream_t>(stream_ptr_));
    // Convert to 2-D indices
    ConvertTo2DIndices(unique_indices, output_indices, input_shape, post_output_size_,
                       reinterpret_cast<cudaStream_t>(stream_ptr_));
    // Coalesce values at the same index
    CalUniqueValues(idx, input_values, output_values, post_output_size_, num_values_,
                    reinterpret_cast<cudaStream_t>(stream_ptr_));
    // Copy shape
    CopyShape(input_shape, output_shape, dims_, reinterpret_cast<cudaStream_t>(stream_ptr_));
    return true;
  }

  bool Init(const CNodePtr &kernel_node) override {
    auto kernel_name = common::AnfAlgo::GetCNodeName(kernel_node);
    kernel_node_ = kernel_node;
    std::vector<size_t> indices_shape = AnfAlgo::GetInputDeviceShapeAdaptively(kernel_node, 0);
    std::vector<size_t> values_shape = AnfAlgo::GetInputDeviceShapeAdaptively(kernel_node, 1);
    std::vector<size_t> shape_shape = AnfAlgo::GetInputDeviceShapeAdaptively(kernel_node, 2);
    bool is_null_indices_ = CHECK_SHAPE_NULL(indices_shape, kernel_name, "indices");
    bool is_null_values_ = CHECK_SHAPE_NULL(values_shape, kernel_name, "values");
    bool is_null_shape_ = CHECK_SHAPE_NULL(shape_shape, kernel_name, "shape");
    is_null_input_ = is_null_indices_ || is_null_values_ || is_null_shape_;
    if (is_null_input_) {
      InitSizeLists();
      return true;
    }
    num_indices_ = indices_shape[1];
    num_values_ = values_shape[0];
    dims_ = shape_shape[0];
    if (dims_ < 2) {
      MS_LOG_EXCEPTION << "shape should have 2 non-negative values, but got " << dims_ << "values!";
    }
    input_indices_size_ = num_indices_ * 2 * sizeof(T);
    input_values_size_ = num_values_ * sizeof(S);
    input_shape_size_ = 2 * sizeof(T);
    output_indices_size_ = input_indices_size_;
    output_values_size_ = input_values_size_;
    output_shape_size_ = input_shape_size_;
    InitSizeLists();
    is_need_retrieve_output_shape_ = true;
    return true;
  }

  void ResetResource() noexcept override {
    input_indices_size_ = 0;
    input_values_size_ = 0;
    input_shape_size_ = 0;
    output_indices_size_ = 0;
    output_values_size_ = 0;
    output_shape_size_ = 0;
    num_indices_ = 0;
    num_values_ = 0;
    dims_ = 0;
    post_output_size_ = 0;
    is_null_input_ = false;
    stream_ptr_ = nullptr;
    input_size_list_.clear();
    output_size_list_.clear();
    workspace_size_list_.clear();
  }

 protected:
  void InitSizeLists() override {
    input_size_list_.push_back(input_indices_size_);
    input_size_list_.push_back(input_values_size_);
    input_size_list_.push_back(input_shape_size_);
    output_size_list_.push_back(output_indices_size_);
    output_size_list_.push_back(output_values_size_);
    output_size_list_.push_back(output_shape_size_);
    workspace_size_list_.push_back(input_indices_size_);
    workspace_size_list_.push_back(input_indices_size_);
    workspace_size_list_.push_back(input_indices_size_);
    workspace_size_list_.push_back(input_indices_size_);
    workspace_size_list_.push_back(input_indices_size_);
  }

  void SyncData() override {
    CHECK_CUDA_RET_WITH_EXCEPT(kernel_node_, cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream_ptr_)),
                               "cudaStreamSynchronized failed");
    std::vector<TypeId> type_ids;
    std::vector<std::vector<size_t>> shapes;
    size_t output_num = common::AnfAlgo::GetOutputTensorNum(kernel_node_.lock());
    for (size_t i = 0; i < output_num; ++i) {
      std::vector<size_t> shape = common::AnfAlgo::GetOutputInferShape(kernel_node_.lock(), i);
      if (i == 0) {
        shape[1] = post_output_size_;
      } else if (i == 1) {
        shape[0] = post_output_size_;
      }
      TypeId type_id = common::AnfAlgo::GetOutputInferDataType(kernel_node_.lock(), i);
      type_ids.emplace_back(type_id);
      shapes.emplace_back(shape);
    }
    common::AnfAlgo::SetOutputInferTypeAndShape(type_ids, shapes, kernel_node_.lock().get());
  }

 private:
  void *stream_ptr_;
  size_t input_indices_size_;
  size_t input_values_size_;
  size_t input_shape_size_;
  size_t output_indices_size_;
  size_t output_values_size_;
  size_t output_shape_size_;
  int post_output_size_;
  bool is_null_input_;
  int dims_;
  int num_indices_;
  int num_values_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_ARRAYS_COALESCE_GPU_KERNEL_H_