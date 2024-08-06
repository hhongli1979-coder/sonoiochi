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
#include "nnacl/infer/conv3d_infer.h"
#include "nnacl/infer/infer_register.h"
#include "nnacl/tensor_c_utils.h"
#include <stdio.h>

// int ConvInferShape(int input_h, int input_w, int *output_h, int *output_w, ConvParameter *param) {
//   int kernel_w = param->kernel_w_;
//   int kernel_h = param->kernel_h_;
//   int stride_w = param->stride_w_;
//   int stride_h = param->stride_h_;
//   int dilate_w = param->dilation_w_;
//   int dilate_h = param->dilation_h_;
//
//   if (stride_w == 0 || stride_h == 0) {
//     return NNACL_PARAM_INVALID;
//   }
//   if (INT_MUL_OVERFLOW(kernel_h, dilate_h) || INT_MUL_OVERFLOW(kernel_w, dilate_w)) {
//     return NNACL_ERRCODE_MUL_OVERFLOW;
//   }
//   if (param->pad_mode_ == Pad_same) {  // maybe error
//     *output_w = ceil((float)(input_w) / (float)(stride_w));
//     *output_h = ceil((float)(input_h) / (float)(stride_h));
//     int pad_h_all = ((*output_h - 1) * stride_h + (kernel_h - 1) * dilate_h + 1 - input_h);
//     int pad_w_all = ((*output_w - 1) * stride_w + (kernel_w - 1) * dilate_w + 1 - input_w);
//     if (pad_h_all < 0) {
//       param->pad_u_ = param->pad_d_ = 0;
//     } else {
//       param->pad_u_ = pad_h_all / 2;
//       param->pad_d_ = pad_h_all - param->pad_u_;
//     }
//     if (pad_w_all < 0) {
//       param->pad_l_ = param->pad_r_ = 0;
//     } else {
//       param->pad_l_ = pad_w_all / 2;
//       param->pad_r_ = pad_w_all - param->pad_l_;
//     }
//   } else if (param->pad_mode_ == Pad_valid) {
//     *output_w = ceil(((float)(input_w) + param->pad_l_ + param->pad_r_ - ((float)(kernel_w)-1) * (float)(dilate_w)) /
//                      (float)(stride_w));
//     *output_h = ceil(((float)(input_h) + param->pad_u_ + param->pad_d_ - ((float)(kernel_h)-1) * (float)(dilate_h)) /
//                      (float)(stride_h));
//   } else {
//     int kernel_width = (kernel_w - 1) * dilate_w + 1;
//     int kernel_height = (kernel_h - 1) * dilate_h + 1;
//     *output_w = ((input_w) + param->pad_l_ + param->pad_r_ - kernel_width) / stride_w + 1;
//     *output_h = ((input_h) + param->pad_u_ + param->pad_d_ - kernel_height) / stride_h + 1;
//   }
//
//   return NNACL_OK;
// }

int Conv3dInferShape(const TensorC *const *inputs, size_t inputs_size, TensorC **outputs, size_t outputs_size,
                     OpParameter *parameter) {
  const TensorC *input_tensor = inputs[0];
  printf("input_tensor->format_ %d\n", input_tensor->format_);
//  if (input_tensor->format_ != Format_NHWC && input_tensor->format_ != Format_KHWC &&
//      input_tensor->format_ != Format_NC4HW4 && input_tensor->format_ != Format_NC8HW8) {
//    printf("input_tensor->format_  return ERROR\n");
//    fflush(stdout);
//    return NNACL_FORMAT_ERROR;
//  }
  const TensorC *weight_tensor = inputs[1];
  printf("weight_tensor->format_ %d\n", weight_tensor->format_);

//  if (weight_tensor->format_ != Format_NHWC && weight_tensor->format_ != Format_KHWC) {
//    printf("weight_tensor->format_ return ERROR\n");
//    fflush(stdout);
//    return NNACL_FORMAT_ERROR;
//  }

  int i;
  size_t input_tensor_size = sizeof(input_tensor->shape_) / sizeof(input_tensor->shape_[0]);
  printf("input_tensor->shape_, size is %ld. \n", input_tensor_size);
  fflush(stdout);
  for (i = 0; i < input_tensor_size; i++) {
    printf("%d, ", input_tensor->shape_[i]);
    fflush(stdout);
  }

  size_t weight_tensor_size = sizeof(weight_tensor->shape_) / sizeof(weight_tensor->shape_[0]);
  printf("weight_tensor->shape_, size is %ld. \n", weight_tensor_size);
  fflush(stdout);
  for (i = 0; i < weight_tensor_size; i++) {
    printf("%d, ", weight_tensor->shape_[i]);
    fflush(stdout);
  }
  //  MS_LOG(ERROR) << "input tensor shape: " << input_tensor->shape_ << ", weight tensor shape: " <<
  //  weight_tensor->shape_; TensorC *out_tensor = outputs[0]; if (out_tensor->format_ != Format_NC4HW4) {
  //    out_tensor->format_ = input_tensor->format_;
  //  }
  //  out_tensor->data_type_ = input_tensor->data_type_;
  //  ConvParameter *param = (Conv3DParameter *)parameter;
  //  //  if (param->group_ == 0) {
  //  //    param->group_ = weight_tensor->shape_[0];
  //  //  }
  //  param->output_channel_ = weight_tensor->shape_[0];
  //  if (!InferFlag(inputs, inputs_size)) {
  //    return NNACL_INFER_INVALID;
  //  }
  //  param->kernel_d_ = param->kernel_d_ != -1 ? param->kernel_d_ : weight_tensor->shape_[1];
  //  param->kernel_h_ = param->kernel_h_ != -1 ? param->kernel_h_ : weight_tensor->shape_[1];
  //  param->kernel_w_ = param->kernel_w_ != -1 ? param->kernel_w_ : weight_tensor->shape_[2];
  //
  //  if (input_tensor->shape_size_ == 0) {
  //    return NNACL_INFER_INVALID;
  //  }
  //
  //  int output_w = 0, output_h = 0;
  //  ret = ConvInferShape(GetHeight(input_tensor), GetWidth(input_tensor), &output_h, &output_w, param);
  //  if (ret != NNACL_OK) {
  //    return ret;
  //  }
  //
  //  out_tensor->shape_size_ = input_tensor->shape_size_;
  //  SetBatch(out_tensor, GetBatch(input_tensor));
  //  SetChannel(out_tensor, GetBatch(weight_tensor));
  //  output_h = output_h >= 0 ? output_h : 1;
  //  SetHeight(out_tensor, output_h);
  //  output_w = output_w >= 0 ? output_w : 1;
  //  SetWidth(out_tensor, output_w);

  //  param->input_batch_ = GetBatch(input_tensor);
  //  param->input_h_ = GetHeight(input_tensor);
  //  param->input_w_ = GetWidth(input_tensor);
  //  param->input_channel_ = GetChannel(input_tensor);
  //
  //  param->output_batch_ = GetBatch(out_tensor);
  //  param->output_h_ = GetHeight(out_tensor);
  //  param->output_w_ = GetWidth(out_tensor);
  //  param->output_channel_ = GetChannel(out_tensor);
  //  param->out_format_ = out_tensor->format_;
  return NNACL_OK;
}

REG_INFER(Conv3D, PrimType_Inner_Conv3D, Conv3dInferShape)
