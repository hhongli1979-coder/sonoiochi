/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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
#include "backend/kernel_compiler/cpu/conv2d_cpu_kernel.h"
#include <string>
#include <algorithm>
#include "utils/ms_utils.h"
#include "runtime/device/cpu/cpu_device_address.h"
#include "backend/kernel_compiler/cpu/conv2d_common_kernel.h"
#include "backend/kernel_compiler/cpu/conv2d1x1_kernel.h"

namespace mindspore {
namespace kernel {
std::vector<int> padding(size_t input, int stride, int kernel, int dilation) {
  std::vector<int> padding;
  int len = SizeToInt(input);
  int out = (len + stride - 1) / stride;
  int effective_k = (kernel - 1) * dilation + 1;
  int pad_along = std::max(0, (out - 1) * stride + effective_k - len);
  int pad = pad_along / 2;
  padding.emplace_back(pad);
  padding.emplace_back(pad_along - pad);
  return padding;
}
std::vector<int> Conv2DCPUKernel::GetPad(PadMode pad_mode, const CNodePtr &kernel_node) {
  std::vector<int> pad;
  if (pad_mode == Pad_same) {
    auto pad_h = padding(conv_param_.input_h_, conv_param_.stride_h_, conv_param_.kernel_h_, conv_param_.dilation_h_);
    auto pad_w = padding(conv_param_.input_w_, conv_param_.stride_w_, conv_param_.kernel_w_, conv_param_.dilation_w_);
    pad.insert(pad.end(), pad_h.begin(), pad_h.end());
    pad.insert(pad.end(), pad_w.begin(), pad_w.end());
  } else if (pad_mode == Pad_valid) {
    const size_t pad_length = 4;
    pad.insert(pad.begin(), pad_length, 0);
  } else {
    auto pad_list = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(kernel_node, PAD_LIST);
    std::transform(pad_list.begin(), pad_list.end(), std::back_inserter(pad), [](int64_t ele) { return LongToInt(ele); });
  }
  return pad;
}

void Conv2DCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  std::vector<size_t> input_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  std::vector<size_t> weight_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  std::vector<size_t> output_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
  const size_t expect_rank = 4;
  if (input_shape.size() != expect_rank || weight_shape.size() != expect_rank) {
    MS_LOG(EXCEPTION) << "Conv2d only support 4-D inputs!";
  }
  if (input_shape[1] != weight_shape[1]) {
    MS_LOG(EXCEPTION) << "Conv2d requires input channel should be equal to weight channel!";
  }

  size_t group = LongToSize(AnfAlgo::GetNodeAttr<int64_t>(kernel_node, GROUP));
  if (group > 1) {
    if (input_shape[1] % group != 0) {
      MS_LOG(EXCEPTION) << "Conv2d channels should be divided by group!";
    }
  }

  auto kernel_size = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(kernel_node, KERNEL_SIZE);
  const size_t expect_kernel_size = 2;
  if (kernel_size.size() != expect_kernel_size) {
    MS_LOG(EXCEPTION) << "Conv2D kernel_size should be " << expect_kernel_size << ", but got " << kernel_size.size();
  }

  auto stride = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(kernel_node, STRIDE);
  if (stride.size() != expect_rank) {
    MS_LOG(EXCEPTION) << "Conv2D stride size should be " << expect_rank << ", but got " << stride.size();
  }
  if (stride[0] != 1 || stride[1] != 1) {
    MS_LOG(EXCEPTION) << "Conv2d stride only support 1 in N axis and C axis!";
  }

  auto dilation = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(kernel_node, DILATION);
  if (dilation.size() != expect_rank) {
    MS_LOG(EXCEPTION) << "Conv2D dilation size should be " << expect_rank << ", but got " << dilation.size();
  }
  if (dilation[0] != 1 || dilation[1] != 1) {
    MS_LOG(EXCEPTION) << "Conv2d dilation only support 1 in N axis and C axis!";
  }

  const std::string pad_mode_str = AnfAlgo::GetNodeAttr<std::string>(kernel_node, PAD_MODE);
  const std::unordered_map<std::string, PadMode> pad_map = {{"pad", Pad_pad}, {"same", Pad_same}, {"valid", Pad_valid}};
  auto pad_pair = pad_map.find(pad_mode_str);
  if (pad_pair == pad_map.end()) {
    MS_LOG(EXCEPTION) << "Conv2d pad_mode only support 'pad', 'same', and 'valid', but got " << pad_mode_str;
  }

  std::vector<int> pad = GetPad(pad_pair->second, kernel_node);
  const size_t expect_pad_size = 4;
  if (pad.size() != expect_pad_size) {
    MS_LOG(EXCEPTION) << "Conv2D pad size should be " << expect_pad_size << ", but got " << pad.size();
  }

  conv_param_.input_batch_ = SizeToInt(input_shape[0]);
  conv_param_.input_channel_ = SizeToInt(input_shape[1]);
  conv_param_.input_h_ = SizeToInt(input_shape[2]);
  conv_param_.input_w_ = SizeToInt(input_shape[3]);
  conv_param_.output_batch_ = SizeToInt(output_shape[0]);
  conv_param_.output_channel_ = SizeToInt(output_shape[1]);
  conv_param_.output_h_ = SizeToInt(output_shape[2]);
  conv_param_.output_w_ = SizeToInt(output_shape[3]);

  conv_param_.kernel_h_ = LongToInt(kernel_size[0]);
  conv_param_.kernel_w_ = LongToInt(kernel_size[1]);
  conv_param_.stride_h_ = LongToInt(stride[2]);
  conv_param_.stride_w_ = LongToInt(stride[3]);
  conv_param_.dilation_h_ = LongToInt(dilation[2]);
  conv_param_.dilation_w_ = LongToInt(dilation[3]);
  conv_param_.pad_u_ = pad[0];
  conv_param_.pad_d_ = pad[1];
  conv_param_.pad_l_ = pad[2];
  conv_param_.pad_r_ = pad[3];

  conv_param_.group_ = group;
  conv_param_.pad_mode_ = pad_pair->second;
  conv_param_.act_type_ = ActType_No;

  if (conv_param_.group_ == 1) {
    if (conv_param_.kernel_w_ == 1 && conv_param_.kernel_h_ == 1) {
      execute_kernel_ = new (std::nothrow) Conv2D1X1Kernel(&conv_param_);
    } else {
      execute_kernel_ = new (std::nothrow) Conv2DCommonKernel(&conv_param_);
    }
    if (execute_kernel_ != nullptr) {
        execute_kernel_->Init(kernel_node);
    } else {
      MS_LOG(EXCEPTION) << "Conv2D create execute kernel failed.";
    }
  } else {
    MS_LOG(EXCEPTION) << "Conv2D not support depth wise convolution.";
  }
}

bool Conv2DCPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                const std::vector<kernel::AddressPtr> &workspace,
                                const std::vector<kernel::AddressPtr> &outputs) {
  const size_t expect_input_size = 2;
  const size_t expect_output_size = 2;
  const std::string kernel_name = "Conv2D";
  CheckInputsNum(inputs.size(), expect_input_size, kernel_name);
  CheckOutputsNum(outputs.size(), expect_output_size, kernel_name);
  return execute_kernel_->Launch(inputs, workspace, outputs);
}
}  // namespace kernel
}  // namespace mindspore
