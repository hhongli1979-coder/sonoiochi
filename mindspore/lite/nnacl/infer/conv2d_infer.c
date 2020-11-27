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
#include "nnacl/infer/conv2d_infer.h"

void ConvInferShape(int input_h, int input_w, int *output_h, int *output_w, ConvParameter *param) {
  //MS_ASSERT(this->primitive_ != nullptr);
  //int kernel_w = GetKernelW();
  int kernel_w = param->kernel_w_;
  int kernel_h = param->kernel_h_;
  int stride_w = param->stride_w_;
  int stride_h = param->stride_h_;
  int dilate_w = param->dilation_w_;
  int dilate_h = param->dilation_h_;

  //if (GetPadMode() == schema::PadMode_SAME_UPPER) {
  if (param->pad_mode_ == PadMode_SAME_UPPER) {
    *output_w = ceil((float)(input_w) / (float)(stride_w));
    *output_h = ceil((float)(input_h) / (float)(stride_h));
    int pad_h_all = ((*output_h - 1) * stride_h + (kernel_h - 1) * dilate_h + 1 - input_h);
    int pad_w_all = ((*output_w - 1) * stride_w + (kernel_w - 1) * dilate_w + 1 - input_w);
    if (pad_h_all < 0) {
      param->pad_u_ = param->pad_d_ = 0;
    } else {
      param->pad_u_ = pad_h_all / 2;
      param->pad_d_ = pad_h_all - param->pad_u_;
    }
    if (pad_w_all < 0) {
      param->pad_l_ = param->pad_r_ = 0;
    } else {
      param->pad_l_ = pad_w_all / 2;
      param->pad_r_ = pad_w_all - param->pad_l_;
    }
  } else {
    *output_w = ceil(((float)(input_w) + param->pad_l_ + param->pad_r_ -
                           ((float)(kernel_w) - 1) * (float)(dilate_w)) /
                          (float)(stride_w));
    *output_h = ceil(((float)(input_h) + param->pad_u_ + param->pad_d_ -
                           ((float)(kernel_h) - 1) * (float)(dilate_h)) /
                          (float)(stride_h));
  }
}

int Conv2dInferShape(const TensorC **inputs, size_t inputs_size, TensorC **outputs, size_t outputs_size, OpParameter *parameter) {
  if (inputs_size != 2 && inputs_size != 3) {
    //MS_LOG(ERROR) << "Add should has two or three inputs";
    //return RET_ERROR;
    return NNACL_ERR;
  }
  if (outputs_size != 1) {
    //MS_LOG(ERROR) << "Add should has one outputs";
    //return RET_ERROR;
    return NNACL_ERR;
  }
  //auto *input_tensor = inputs_.front();
  const TensorC *input_tensor = inputs[0];
  //auto *weight_tensor = inputs_.at(1);
  const TensorC *weight_tensor = inputs[1];
  //auto *out_tensor = outputs_.front();
  TensorC *out_tensor = outputs[0];
  //MS_ASSERT(input_tensor != nullptr);
  if (input_tensor ==NULL) return NNACL_NULL_PTR;
  //MS_ASSERT(out_tensor != nullptr);
  if (out_tensor == NULL) return NNACL_NULL_PTR;

  //out_tensor->set_format(input_tensor->format());
  out_tensor->format_ =  input_tensor->format_;
  out_tensor->data_type_ = input_tensor->data_type_;
  ConvParameter *param = (ConvParameter *) parameter;
  //pad_l_ = GetPadLeft();
  //pad_u_ = GetPadUp();
  //pad_d_ = GetPadDown();
  //pad_r_ = GetPadRight();

  //if (!infer_flag()) {
  if (!param->op_parameter_.infer_flag_) {
    //return RET_OK;
    return NNACL_OK;
  }
  //auto in_shape = input_tensor->shape();
  const int *in_shape = input_tensor->shape_;
  //int input_h = in_shape.at(1);
  int input_h = in_shape[1];
  int input_w = in_shape[2];
  int output_w = 0, output_h = 0;

  //this->ConvInferShape(input_h, input_w, &output_h, &output_w);
  ConvInferShape(input_h, input_w, &output_h, &output_w, param);

  //std::vector<int> out_shape{input_tensor->shape()};
  int out_shape[MAX_SHAPE_SIZE];
  size_t out_shape_size = 0;
  ShapeSet(input_tensor->shape_, input_tensor->shape_size_, out_shape, &out_shape_size);
  //out_shape.at(1) = output_h > 0 ? output_h : 1;
  out_shape[1] = output_h > 0 ? output_h : 1;
  out_shape[2] = output_w > 0 ? output_w : 1;
  //out_shape[3] = weight_tensor->shape()[0];
  out_shape[3] = weight_tensor->shape_[0];
  //out_tensor->set_shape(out_shape);
  SetShapeArray(out_tensor, out_shape, out_shape_size);
}