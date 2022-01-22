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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_AVG_POOL_3D_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_AVG_POOL_3D_GPU_KERNEL_H_

#include <vector>
#include <string>
#include <algorithm>
#include "backend/kernel_compiler/gpu/gpu_kernel.h"
#include "backend/kernel_compiler/gpu/gpu_kernel_factory.h"
#include "backend/kernel_compiler/gpu/cuda_impl/pad_impl.cuh"
#include "backend/kernel_compiler/gpu/kernel_constants.h"
#include "backend/kernel_compiler/gpu/cuda_impl/avg_pool3d_impl.cuh"

namespace mindspore {
namespace kernel {
constexpr size_t kDepthOffset = 2;
enum kAxisIdx : int { kD = 0, kH, kW };

size_t GetOutShape(size_t input_size, size_t kernel_size, size_t pad_l, size_t pad_r, size_t stride, bool ceil_mode) {
  size_t output_size = (input_size + pad_l + pad_r - kernel_size + (ceil_mode ? stride - 1 : 0)) / stride + 1;
  // make sure that the last pooling starts inside the input
  if (pad_l != 0 && ((output_size - 1) * stride >= input_size + pad_l)) {
    --output_size;
  }
  return output_size;
}

void GetAxisPad(size_t dhw, size_t kernel_size, size_t stride, size_t *padding_l, size_t *padding_r) {
  size_t tail = dhw % stride;
  auto pad = std::max((tail > 0 ? kernel_size - tail : kernel_size - stride), (size_t)0);
  *padding_l = std::floor(pad >> 1);
  *padding_r = pad - *padding_l;
}

template <typename T>
class AvgPool3DGpuKernel : public GpuKernel {
 public:
  AvgPool3DGpuKernel() {}
  ~AvgPool3DGpuKernel() override = default;

  const std::vector<size_t> &GetInputSizeList() const override { return input_size_list_; }
  const std::vector<size_t> &GetOutputSizeList() const override { return output_size_list_; }
  const std::vector<size_t> &GetWorkspaceSizeList() const override { return workspace_size_list_; }

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) {
    T *input_addr = GetDeviceAddress<T>(inputs, 0);
    T *output_addr = GetDeviceAddress<T>(outputs, 0);
    AVG_POOL3D_PARA pool_para;
    pool_para.in_size_d = in_size_[0];
    pool_para.in_size_h = in_size_[1];
    pool_para.in_size_w = in_size_[2];
    pool_para.out_size_d = out_size_[0];
    pool_para.out_size_h = out_size_[1];
    pool_para.out_size_w = out_size_[2];
    pool_para.kernel_size_d = kernel_size_[0];
    pool_para.kernel_size_h = kernel_size_[1];
    pool_para.kernel_size_w = kernel_size_[2];
    pool_para.stride_size_d = stride_size_[0];
    pool_para.stride_size_h = stride_size_[1];
    pool_para.stride_size_w = stride_size_[2];
    pool_para.padding_d_l = padding_l_[0];
    pool_para.padding_h_l = padding_l_[1];
    pool_para.padding_w_l = padding_l_[2];
    pool_para.padding_d_r = padding_r_[0];
    pool_para.padding_h_r = padding_r_[1];
    pool_para.padding_w_r = padding_r_[2];

    ApplyAvgPool3D(output_size_ / sizeof(T), channels_, input_addr, output_addr, pool_para,
                   count_include_pad_, divisor_override_, reinterpret_cast<cudaStream_t>(stream_ptr));
    return true;
  }

  bool Init(const CNodePtr &kernel_node) {
    MS_EXCEPTION_IF_NULL(kernel_node);
    if (!CheckParam(kernel_node)) {
      return false;
    }
    std::vector<size_t> src_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
    batches_ = src_shape[0];
    channels_ = src_shape[1];
    (void)std::transform(src_shape.begin() + kDepthOffset, src_shape.end(), std::back_inserter(in_size_),
                         [](const size_t &value) { return static_cast<int64_t>(value); });

    data_type_ = AnfAlgo::GetPrevNodeOutputInferDataType(kernel_node, 0);

    auto kernel_size = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(kernel_node, "kernel_size");
    (void)std::transform(kernel_size.begin(), kernel_size.end(), std::back_inserter(kernel_size_),
                         [](const int64_t &value) { return value; });

    auto stride = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(kernel_node, "strides");
    (void)std::transform(stride.begin(), stride.end(), std::back_inserter(stride_size_),
                         [](const int64_t &value) { return value; });

    padding_l_.resize(kernel_size_.size());
    padding_r_.resize(kernel_size_.size());
    auto pad_mode = AnfAlgo::GetNodeAttr<std::string>(kernel_node, "pad_mode");
    count_include_pad_ = AnfAlgo::GetNodeAttr<bool>(kernel_node, "count_include_pad");
    divisor_override_ = AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "divisor_override");
    if (pad_mode == "same" || pad_mode == "SAME") {
      (void)std::transform(src_shape.begin() + kDepthOffset, src_shape.end(), std::back_inserter(out_size_),
                           [](const size_t &value) { return static_cast<int64_t>(value); });

      for (size_t i = 0; i < out_size_.size(); ++i) {
        GetAxisPad(out_size_[i], kernel_size[i], stride[i], &padding_l_[i], &padding_r_[i]);
      }
      ceil_mode_ = false;
    } else if (pad_mode == "valid" || pad_mode == "VALID") {
      MS_LOG(INFO) << "pad valid";
      for (size_t i = 0; i < padding_l_.size(); ++i) {
        padding_l_[i] = 0;
        padding_r_[i] = 0;
      }
      ceil_mode_ = false;
      for (size_t i = 0; i < kernel_size_.size(); ++i) {
        auto shape =
          GetOutShape(in_size_[i], kernel_size_[i], padding_l_[i], padding_r_[i], stride_size_[i], ceil_mode_);
        out_size_.emplace_back(shape);
      }
    } else {
      auto pad_list = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(kernel_node, "pad_list");
      for (size_t i = 0; i < padding_l_.size(); ++i) {
        padding_l_[i] = pad_list[i << 1];
        padding_r_[i] = pad_list[(i << 1) + 1];
      }
      ceil_mode_ = AnfAlgo::GetNodeAttr<bool>(kernel_node, "ceil_mode");
      for (size_t i = 0; i < kernel_size_.size(); ++i) {
        auto shape =
          GetOutShape(in_size_[i], kernel_size_[i], padding_l_[i], padding_r_[i], stride_size_[i], ceil_mode_);
        out_size_.emplace_back(shape);
      }
    }

    input_size_ = sizeof(T);
    output_size_ = sizeof(T);
    for (size_t i = 0; i < src_shape.size(); i++) {
      input_size_ *= src_shape[i];
    }

    auto out_shape = AnfAlgo::GetOutputInferShape(kernel_node, 0);
    for (size_t i = 0; i < out_shape.size(); i++) {
      output_size_ *= out_shape[i];
    }

    InitSizeLists();
    return true;
  }

 protected:
  void InitSizeLists() override {
    input_size_list_.push_back(input_size_);
    output_size_list_.push_back(output_size_);
  }

 private:
  bool CheckParam(const CNodePtr &kernel_node) {
    size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
    size_t output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
    if (input_num != 1) {
      MS_LOG(ERROR) << "Invalid input num, actual:" << input_num << ", expected:1.";
      return false;
    }

    if (output_num != 1) {
      MS_LOG(ERROR) << "Invalid output num, actual:" << output_num << ", expected:1.";
      return false;
    }
    return true;
  }

  TypeId data_type_{kTypeUnknown};
  size_t batches_{0};
  size_t channels_{0};
  std::vector<size_t> in_size_;
  std::vector<size_t> out_size_;
  std::vector<size_t> kernel_size_;
  std::vector<size_t> stride_size_;
  std::vector<size_t> padding_l_;
  std::vector<size_t> padding_r_;
  bool ceil_mode_{false};
  bool count_include_pad_{true};
  int64_t divisor_override_{0};

  size_t input_size_;
  size_t output_size_;
  size_t workspace_size_;
  std::vector<size_t> input_size_list_;
  std::vector<size_t> output_size_list_;
  std::vector<size_t> workspace_size_list_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_AVG_POOL_3D_GPU_KERNEL_H_
