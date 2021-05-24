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
#include "backend/kernel_compiler/cpu/avg_pool_3d_cpu_kernel.h"
#include <string>
#include <algorithm>
#include "utils/ms_utils.h"
#include "runtime/device/cpu/cpu_device_address.h"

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

void AvgPool3dCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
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
  if (pad_mode == PAD_MODE_LOWER_SAME || pad_mode == PAD_MODE_UPPER_SAME) {
    (void)std::transform(src_shape.begin() + kDepthOffset, src_shape.end(), std::back_inserter(out_size_),
                         [](const size_t &value) { return static_cast<int64_t>(value); });

    for (size_t i = 0; i < out_size_.size(); ++i) {
      GetAxisPad(out_size_[i], kernel_size[i], stride[i], &padding_l_[i], &padding_r_[i]);
    }
    ceil_mode_ = false;
    count_include_pad_ = false;
    divisor_override_ = 0;
  } else if (pad_mode == PAD_MODE_LOWER_VALID || pad_mode == PAD_MODE_UPPER_VALID) {
    MS_LOG(INFO) << "pad valid";
    for (size_t i = 0; i < padding_l_.size(); ++i) {
      padding_l_[i] = 0;
      padding_r_[i] = 0;
    }
    ceil_mode_ = false;
    count_include_pad_ = true;
    divisor_override_ = 0;
    for (size_t i = 0; i < kernel_size_.size(); ++i) {
      auto shape = GetOutShape(in_size_[i], kernel_size_[i], padding_l_[i], padding_r_[i], stride_size_[i], ceil_mode_);
      out_size_.emplace_back(shape);
    }
  } else {
    auto pad_list = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(kernel_node, "pad_list");
    for (size_t i = 0; i < padding_l_.size(); ++i) {
      padding_l_[i] = pad_list[i << 1];
      padding_r_[i] = pad_list[(i << 1) + 1];
    }
    ceil_mode_ = AnfAlgo::GetNodeAttr<bool>(kernel_node, "ceil_mode");
    count_include_pad_ = AnfAlgo::GetNodeAttr<bool>(kernel_node, "count_include_pad");
    divisor_override_ = AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "divisor_override");
    for (size_t i = 0; i < kernel_size_.size(); ++i) {
      auto shape = GetOutShape(in_size_[i], kernel_size_[i], padding_l_[i], padding_r_[i], stride_size_[i], ceil_mode_);
      out_size_.emplace_back(shape);
    }
  }
}

template <typename T>
bool AvgPool3dCPUKernel::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                      const std::vector<kernel::AddressPtr> &outputs) {
  T *input_addr = reinterpret_cast<T *>(inputs[0]->addr);
  T *output_addr = reinterpret_cast<T *>(outputs[0]->addr);

  const int64_t input_stride = channels_ * in_size_[kD] * in_size_[kH] * in_size_[kW];
  const int64_t output_stride = channels_ * out_size_[kD] * out_size_[kH] * out_size_[kW];
  const int64_t in_d = in_size_[kD];
  const int64_t in_h = in_size_[kH];
  const int64_t in_w = in_size_[kW];
  const int64_t out_d = out_size_[kD];
  const int64_t out_h = out_size_[kH];
  const int64_t out_w = out_size_[kW];
  const int kerD = kernel_size_[kD];
  const int kerH = kernel_size_[kH];
  const int kerW = kernel_size_[kW];
  const int strD = stride_size_[kD];
  const int strH = stride_size_[kH];
  const int strW = stride_size_[kW];
  const int padD = padding_l_[kD];
  const int padH = padding_l_[kH];
  const int padW = padding_l_[kW];
  const int64_t in_stride = in_d * in_h * in_w;
  const int64_t out_stride = out_d * out_h * out_w;
  // const int64_t size = out_stride * sizeof(T);
  const int64_t d_max = in_d + padD;
  const int64_t h_max = in_h + padH;
  const int64_t w_max = in_w + padW;
  const bool count_include_pad = count_include_pad_;
  int64_t divisor = divisor_override_;

  std::function<void(size_t, size_t)> task;
  task = [&](size_t start, size_t end) {
    for (size_t p = start; p < end; ++p) {
      T *input = input_addr + p * input_stride;
      T *output = output_addr + p * output_stride;

      for (size_t k = 0; k < channels_; ++k) {
        T *ip = input + k * in_stride;
        T *op = output + k * out_stride;

        for (int64_t d = 0; d < out_d; ++d) {
          int64_t d_start = d * strD - padD;
          int64_t d_end = std::min(d_start + kerD, d_max);
          int64_t d_start2 = std::max(d_start, (int64_t)0);
          int64_t d_end2 = std::min(d_end, in_d);
          for (int64_t h = 0; h < out_h; ++h) {
            int64_t h_start = h * strH - padH;
            int64_t h_end = std::min(h_start + kerH, h_max);
            int64_t h_start2 = std::max(h_start, (int64_t)0);
            int64_t h_end2 = std::min(h_end, in_h);
            for (int64_t w = 0; w < out_w; ++w) {
              int64_t w_start = w * strW - padW;
              int64_t w_end = std::min(w_start + kerW, w_max);
              int64_t w_start2 = std::max(w_start, (int64_t)0);
              int64_t w_end2 = std::min(w_end, in_w);

              if (divisor_override_ == 0) {
                if (count_include_pad) {
                  divisor = (d_end - d_start) * (h_end - h_start) * (w_end - w_start);
                } else {
                  divisor = (d_end2 - d_start2) * (h_end2 - h_start2) * (w_end2 - w_start2);
                }
              }

              T sum = static_cast<T>(0.0);
              for (auto dd = d_start2; dd < d_end2; ++dd) {
                for (auto hh = h_start2; hh < h_end2; ++hh) {
                  for (auto ww = w_start2; ww < w_end2; ++ww) {
                    sum += *(ip + (dd * in_h + hh) * in_w + ww);
                  }
                }
              }
              *op++ = sum / divisor;
            }
          }
        }
      }
    }
  };

  CPUKernelUtils::ParallelFor(task, batches_);
  return true;
}

bool AvgPool3dCPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                const std::vector<kernel::AddressPtr> &workspace,
                                const std::vector<kernel::AddressPtr> &outputs) {
  if (inputs.empty() || outputs.empty()) {
    MS_LOG(EXCEPTION) << "error input output size!";
  }

  bool ret{true};
  if (data_type_ == kNumberTypeFloat32) {
    ret = LaunchKernel<float>(inputs, outputs);
  } else if (data_type_ == kNumberTypeFloat16) {
    ret = LaunchKernel<float16>(inputs, outputs);
  } else {
    MS_LOG(ERROR) << "Only support float16 and float32!";
    return false;
  }

  return ret;
}
}  // namespace kernel
}  // namespace mindspore
