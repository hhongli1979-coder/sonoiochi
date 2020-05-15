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

#include "kernel/armcpu/common/convolution_base.h"
#include "session/anf_runtime_algorithm.h"

namespace mindspore {
namespace kernel {
static inline void InitConvParam(const CNodePtr &kernel_node, ConvParameter *conv_param) {
  // assume format NHWC
  MS_EXCEPTION_IF_NULL(kernel_node);
  std::vector<size_t> src_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  conv_param->input_batch_ = src_shape[0];
  conv_param->input_h_ = src_shape[1];
  conv_param->input_w_ = src_shape[2];
  conv_param->input_channel_ = src_shape[3];
  std::vector<size_t> dst_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
  conv_param->output_batch_ = dst_shape[0];
  conv_param->output_h_ = dst_shape[1];
  conv_param->output_w_ = dst_shape[2];
  conv_param->output_channel_ = dst_shape[3];

  std::vector<size_t> weight_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  conv_param->kernel_h_ = weight_shape[1];
  conv_param->kernel_w_ = weight_shape[2];
  auto stride = AnfAlgo::GetNodeAttr<std::vector<int>>(kernel_node, "stride");
  conv_param->stride_h_ = stride[1];
  conv_param->stride_w_ = stride[2];
  auto dilation = AnfAlgo::GetNodeAttr<std::vector<int>>(kernel_node, "dilation");
  conv_param->dilation_h_ = dilation[1];
  conv_param->dilation_w_ = dilation[2];
  auto pad = AnfAlgo::GetNodeAttr<std::vector<int>>(kernel_node, "pad");
  conv_param->pad_h_ = pad[1];
  conv_param->pad_w_ = pad[2];

  conv_param->pad_mode_ = AnfAlgo::GetNodeAttr<std::string>(kernel_node, "pad_mode");
  if (conv_param->pad_mode_ == "") {
    conv_param->pad_h_ = ((conv_param->output_h_ - 1) * conv_param->stride_h_ +
                          (conv_param->kernel_h_ - 1) * conv_param->dilation_h_ + 1 - conv_param->input_h_) /
                         2;
    conv_param->pad_w_ = ((conv_param->output_w_ - 1) * conv_param->stride_w_ +
                          (conv_param->kernel_w_ - 1) * conv_param->dilation_w_ + 1 - conv_param->input_w_) /
                         2;
  }
}

static inline void InitIm2ColParam(const ConvParameter *conv_param, Im2ColParameter *im2col_param) {
  im2col_param->kernel_h_ = conv_param->kernel_h_;
  im2col_param->kernel_w_ = conv_param->kernel_w_;
  im2col_param->pad_h_ = conv_param->pad_h_;
  im2col_param->pad_w_ = conv_param->pad_w_;
  im2col_param->dilation_h_ = conv_param->dilation_h_;
  im2col_param->dilation_w_ = conv_param->dilation_w_;
  im2col_param->stride_h_ = conv_param->stride_h_;
  im2col_param->stride_w_ = conv_param->stride_w_;
  im2col_param->input_channel_ = conv_param->input_channel_;
  im2col_param->input_h_ = conv_param->input_h_;
  im2col_param->input_w_ = conv_param->input_w_;
  im2col_param->output_channel_ = conv_param->output_channel_;
  im2col_param->output_h_ = conv_param->output_h_;
  im2col_param->output_w_ = conv_param->output_w_;
}
}  // namespace kernel
}  // namespace mindspore
