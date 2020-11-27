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

#include "nnacl/infer/deconv2d_infer.h"

int Deconv2dInferShape(const TensorC **inputs, size_t inputs_size, TensorC **outputs, size_t outputs_size, OpParameter *parameter) {
  //MS_ASSERT(this->primitive_ != nullptr);
  if (parameter == NULL) return NNACL_NULL_PTR;
  //auto input = inputs_.front();
  const TensorC *input = inputs[0];
  //MS_ASSERT(input != nullptr);
  if (input == NULL) return NNACL_NULL_PTR;
  //auto weight = inputs_.at(1);
  const TensorC *weight = inputs[1];
  //MS_ASSERT(weight != nullptr);
  if (weight == NULL) return NNACL_NULL_PTR;
  //auto output = outputs_.front();
  TensorC *output = outputs[0];
  //MS_ASSERT(output != nullptr);
  if (output == NULL) return NNACL_NULL_PTR;
  //output->set_format(input->format());
  output->format_ = input->format_;
  output->data_type_ = input->data_type_;

  ConvParameter *param = (ConvParameter *) parameter;
  if (!param->op_parameter_.infer_flag_) {
    return NNACL_OK;
  }
  //int32_t input_h = input->Height();
  int32_t input_h = GetHeight(input);
  //int32_t input_w = input->Width();
  int32_t input_w = GetWidth(input);

  //int32_t output_n = input->Batch();
  int32_t output_n = GetBatch(input);
  int32_t output_h = 0;
  int32_t output_w = 0;
  //int32_t output_c = weight->Channel();
  int32_t output_c = GetChannel(weight);

  int kernel_w = param->kernel_w_;
  int kernel_h = param->kernel_h_;
  int stride_w = param->stride_w_;
  int stride_h = param->stride_h_;
  int dilate_w = param->dilation_w_;
  int dilate_h = param->dilation_h_;
  //pad_l_ = GetPadLeft();
  //pad_u_ = GetPadUp();
  //pad_d_ = GetPadDown();
  //pad_r_ = GetPadRight();
  //auto pad_mode = (schema::PadMode)GetPadMode();
  int pad_mode = param->pad_mode_ ;
  if (pad_mode == PadMode_CAFFE || pad_mode == PadMode_NOTSET) {
    output_h = (input_h - 1) * stride_h + ((kernel_h - 1) * dilate_h + 1) - param->pad_u_ - param->pad_d_;
    output_w = (input_w - 1) * stride_w + ((kernel_w - 1) * dilate_w + 1) - param->pad_l_ - param->pad_r_;
  } else if (pad_mode == PadMode_SAME_UPPER) {
    output_h = input_h * stride_h;
    output_w = input_w * stride_w;
  } else if (pad_mode == PadMode_VALID) {
    output_h = (input_h - 1) * stride_h + kernel_h;
    output_w = (input_w - 1) * stride_w + kernel_w;
  } else {
    //MS_LOG(ERROR) << "unsupported pad mode for deconv";
    //return RET_ERROR;
    return NNACL_ERR;
  }
  //std::vector<int> out_shape = {output_n, output_h, output_w, output_c};
  //output->set_shape(out_shape);
  output->shape_size_ = 4;
  output->shape_[0] = output_n;
  output->shape_[1] = output_h;
  output->shape_[2] = output_w;
  output->shape_[3] = output_c;

  if (pad_mode == PadMode_SAME_UPPER) {
    param->pad_u_ = ((input_h - 1) * stride_h + (kernel_h - 1) * dilate_h + 1 - output_h) / 2;
    param->pad_l_ = ((input_w - 1) * stride_w + (kernel_w - 1) * dilate_w + 1 - output_w) / 2;
  } else if (pad_mode == PadMode_VALID) {
    param->pad_u_ = 0;
    param->pad_l_ = 0;
  } else if (pad_mode == PadMode_CAFFE || pad_mode == PadMode_NOTSET) {
  } else {
      return NNACL_ERR;

    //MS_LOG(ERROR) << "unsupported pad mode for deconv";
    //return RET_ERROR;
  }
  return NNACL_OK;
}