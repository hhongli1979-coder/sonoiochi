/**
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_CLASS_MULTILABEL_MARGIN_LOSS_HELPER_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_CLASS_MULTILABEL_MARGIN_LOSS_HELPER_H_
#include <malloc.h>
#include <memory>
#include <string>
#include <vector>
#include "mindapi/base/types.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_class/helper_base.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/multilabel_margin_loss_impl.cuh"

namespace mindspore {
namespace cukernel {
class MultilabelMarginLossAttr : public GpuKernelAttrBase {
 public:
  MultilabelMarginLossAttr() = default;
  ~MultilabelMarginLossAttr() override = default;
  int64_t reduction;
};

template <typename T>
class MultilabelMarginLossHelperGpuKernel : public GpuKernelHelperBase {
 public:
  explicit MultilabelMarginLossHelperGpuKernel(const std::string &kernel_name, const uint32_t &device_id)
      : GpuKernelHelperBase(kernel_name, device_id) {
    batch_size_ = 1;
    class_num_ = 0;
    is_null_input_ = false;
  }

  virtual ~MultilabelMarginLossHelperGpuKernel() = default;
  int CalMemSize(const std::vector<std::vector<int64_t>> &input_shapes,
                 const std::vector<std::vector<int64_t>> &output_shapes) override {
    ResetResource();
    input_shape_ = input_shapes[0];
    target_shape_ = input_shapes[1];
    output_shape_ = output_shapes[0];
    is_target_shape_ = output_shapes[1];
    size_t cur_size = sizeof(T);
    for (const auto &val : input_shape_) {
      cur_size *= val;
    }
    input_size_list_.emplace_back(cur_size);
    cur_size = sizeof(kInt64);
    for (const auto &val : target_shape_) {
      cur_size *= val;
    }
    input_size_list_.emplace_back(cur_size);
    cur_size = sizeof(T);
    for (const auto &val : output_shape_) {
      cur_size *= val;
    }
    output_size_list_.emplace_back(cur_size);
    cur_size = sizeof(bool);
    for (const auto &val : is_target_shape_) {
      cur_size *= val;
    }
    output_size_list_.emplace_back(cur_size);
    return CheckKernelParam();
  }

  int Process(const std::vector<void *> &input_ptrs, const std::vector<void *> &output_ptrs,
              const std::vector<void *> &work_ptrs, void *cuda_stream) override {
    if (is_null_input_) {
      return 0;
    }
    T *input_ptr = nullptr;
    int64_t *target_ptr = nullptr;
    T *output_ptr = nullptr;
    bool *is_target_ptr = nullptr;
    int flag = GetDeviceAddress<T>(input_ptrs, 0, kernel_name_, &input_ptr);
    if (flag != 0) {
      return flag;
    }
    flag = GetDeviceAddress<int64_t>(input_ptrs, 1, kernel_name_, &target_ptr);
    if (flag != 0) {
      return flag;
    }
    flag = GetDeviceAddress<T>(output_ptrs, 0, kernel_name_, &output_ptr);
    if (flag != 0) {
      return flag;
    }
    flag = GetDeviceAddress<bool>(output_ptrs, 1, kernel_name_, &is_target_ptr);
    if (flag != 0) {
      return flag;
    }
    reduction_ = attr_ptr_->reduction;
    // call cuda kernel
    CalMultilabelMarginLoss(input_ptr, target_ptr, is_target_ptr, batch_size_, class_num_, reduction_, output_ptr,
                            device_id_, reinterpret_cast<cudaStream_t>(cuda_stream));
    return 0;
  }

  void SetKernelParam(const GpuKernelAttrBasePtr &kernel_attr) override {
    attr_ptr_ = std::dynamic_pointer_cast<MultilabelMarginLossAttr>(kernel_attr);
  }

 protected:
  int CheckKernelParam() override {
    reduction_ = attr_ptr_->reduction;
    int64_t dims = static_cast<int64_t>(input_shape_.size());
    int64_t min_dim = 1, max_dim = 2;
    if (dims < min_dim || dims > max_dim) {
      MS_LOG(ERROR) << "For '" << kernel_name_ << "', the dim of input should be 0 or 1 or 2 but got " << dims;
      return -1;
    } else if (dims <= 1) {
      batch_size_ = 1;
      class_num_ = dims == 0 ? 1 : input_shape_[0];
    } else {
      batch_size_ = input_shape_[0];
      class_num_ = input_shape_[1];
    }
    int64_t tgt_dims = static_cast<int64_t>(target_shape_.size());
    if (tgt_dims != dims) {
      MS_LOG(ERROR) << "For '" << kernel_name_ << "got the inconsistent target size: [" << tgt_dims
                    << "] for input of size: [" << dims << "]";
      return -1;
    }
    return 0;
  }

 private:
  int64_t reduction_;
  int64_t batch_size_;
  int64_t class_num_;
  std::shared_ptr<MultilabelMarginLossAttr> attr_ptr_;
  std::vector<int64_t> input_shape_;
  std::vector<int64_t> target_shape_;
  std::vector<int64_t> is_target_shape_;
  std::vector<int64_t> output_shape_;
  bool is_null_input_;
};
}  // namespace cukernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_CLASS_MULTILABEL_MARGIN_LOSS_HELPER_H_
