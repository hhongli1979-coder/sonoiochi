/**
 * Copyright 2019-2020 Huawei Technologies Co., Ltd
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

#include "kernel/cpu/arm/populate_parameter.h"
#include "kernel/cpu/arm/opclib/op_attribute.h"
#include "kernel/cpu/arm/opclib/conv.h"
#include "kernel/cpu/arm/opclib/pooling.h"
#include "kernel/cpu/arm/opclib/concat.h"
#include "kernel/cpu/arm/opclib/fullconnection.h"
#include "kernel/cpu/arm/opclib/reshape.h"
#include "kernel/cpu/arm/opclib/softmax.h"
#include "kernel/cpu/arm/opclib/reduce.h"
#include "kernel/cpu/arm/opclib/arithmetic_parameter.h"

namespace mindspore::kernel {
PoolingParameter *PopulatePoolingParam(const lite::OpDef &opDef) {
  auto pooling_attr = opDef.attr_as_Pooling();
  std::unique_ptr<PoolingParameter> parameter(new PoolingParameter);
  parameter->global_ = pooling_attr->global();
  parameter->window_w_ = pooling_attr->windowW();
  parameter->window_h_ = pooling_attr->windowH();
  // todo format
  std::string pad_same = "pad_same";
  std::string pad_valid = "pad_valid";
  std::string pad_caffe = "pad_caffe";
  auto pad_mode = pooling_attr->padMode();
  switch (pad_mode) {
    case lite::PadMode_NOTSET:
      break;
    case lite::PadMode_SAME:
      memcpy(parameter->pad_mode_, pad_same.c_str(), (pad_same.length() + 1) * sizeof(char));
      break;
    case lite::PadMode_VALID:
      memcpy(parameter->pad_mode_, pad_valid.c_str(), (pad_valid.length() + 1) * sizeof(char));
      break;
    case lite::PadMode_CAFFE:
      memcpy(parameter->pad_mode_, pad_caffe.c_str(), (pad_caffe.length() + 1) * sizeof(char));
      break;
    default:
      break;
  }

  parameter->pad_u_ = pooling_attr->padUp();
  parameter->pad_d_ = pooling_attr->padDown();
  parameter->pad_l_ = pooling_attr->padLeft();
  parameter->pad_r_ = pooling_attr->padRight();
  parameter->stride_w_ = pooling_attr->strideW();
  parameter->stride_h_ = pooling_attr->strideH();
  std::string max_pool = "max_pool";
  std::string avg_pool = "avg_pool";
  auto pool_mode = pooling_attr->poolingMode();
  switch (pool_mode) {
    case lite::PoolMode_MAX_POOLING:
      memcpy(parameter->pool_mode_, max_pool.c_str(), (max_pool.length() + 1) * sizeof(char));
      break;
    case lite::PoolMode_MEAN_POOLING:
      memcpy(parameter->pool_mode_, avg_pool.c_str(), (avg_pool.length() + 1) * sizeof(char));
      break;
    default:
      break;
  }
  std::string round_floor = "round_floor";
  std::string round_ceil = "round_ceil";
  auto round_mode = pooling_attr->roundMode();
  switch (round_mode) {
    case lite::RoundMode_FLOOR:
      memcpy(parameter->round_mode_, round_floor.c_str(), (round_floor.length() + 1) * sizeof(char));
      break;
    case lite::RoundMode_CEIL:
      memcpy(parameter->round_mode_, round_ceil.c_str(), (round_ceil.length() + 1) * sizeof(char));
      break;
    default:
      break;
  }

  return parameter.release();
}

FullconnectionParameter *PopulateFullconnectionParameter(const lite::OpDef &opDef) {
  auto param = opDef.attr_as_FullConnection();
  std::unique_ptr<FullconnectionParameter> parameter(new FullconnectionParameter);
  parameter->b_transpose_ = true;
  parameter->a_transpose_ = false;
  parameter->has_bias_ = param->hasBias();
  return parameter.release();
}

ConvParameter *PopulateConvDwParameter(const lite::OpDef &opDef) {
  std::unique_ptr<ConvParameter> parameter(new ConvParameter);
  auto conv_attr = opDef.attr_as_DepthwiseConv2D();
  parameter->kernel_h_ = conv_attr->kernelH();
  parameter->kernel_w_ = conv_attr->kernelW();
  // todo format, group
  parameter->stride_h_ = conv_attr->strideH();
  parameter->stride_w_ = conv_attr->strideW();
  //  parameter->pad_mode_ = conv_attr->padMode();
  // todo pad up, down , left, right
  parameter->pad_h_ = conv_attr->padUp();
  parameter->pad_w_ = conv_attr->padLeft();
  parameter->dilation_h_ = conv_attr->dilateH();
  parameter->dilation_w_ = conv_attr->dilateW();
  //  parameter->act_type_ = conv_attr->activationType();
  return parameter.release();
}

ConvParameter *PopulateConvParameter(const lite::OpDef &opDef) {
  std::unique_ptr<ConvParameter> parameter(new ConvParameter);
  auto conv_attr = opDef.attr_as_Conv2D();
  //  VT_FORMAT = 4,
  //  VT_GROUP = 6,
  //  VT_HASBIAS = 34,
  //  VT_ACTIVATIONTYPE = 36
  parameter->input_channel_ = conv_attr->channelIn();
  parameter->output_channel_ = conv_attr->channelOut();
  parameter->kernel_h_ = conv_attr->kernelH();
  parameter->kernel_w_ = conv_attr->kernelW();
  // todo format, group
  parameter->stride_h_ = conv_attr->strideH();
  parameter->stride_w_ = conv_attr->strideW();
  //  parameter->pad_mode_ = conv_attr->padMode();
  // todo pad up, down , left, right
  parameter->pad_h_ = conv_attr->padUp();
  parameter->pad_w_ = conv_attr->padLeft();
  parameter->dilation_h_ = conv_attr->dilateH();
  parameter->dilation_w_ = conv_attr->dilateW();
  //  parameter->act_type_ = conv_attr->activationType();

  return parameter.release();
}

SoftmaxParameter *PopulateSoftmaxParameter(const lite::OpDef &opDef) {
  auto softmax_attr = opDef.attr_as_SoftMax();
  std::unique_ptr<SoftmaxParameter> parameter(new SoftmaxParameter);
  parameter->axis_ = softmax_attr->axis();
  return parameter.release();
}

ReduceParameter *PopulateReduceParameter(const lite::OpDef &opDef) {
  std::unique_ptr<ReduceParameter> parameter(new ReduceParameter);
  auto reduce = opDef.attr_as_Reduce();
  parameter->keep_dims_ = reduce->keepDims();
  auto axisVector = reduce->axes();
  for (auto iter = axisVector->begin(); iter != axisVector->end(); iter++) {
    parameter->axes_.emplace_back(*iter);
  }
  // todo
//  parameter->mode_ = reduce->mode();
  return parameter.release();
}

OpParameter *PopulateParameter(const lite::OpDef &opDef) {
  auto op_type = opDef.attr_type();
  switch (op_type) {
    case lite::OpT_SoftMax:
      return reinterpret_cast<OpParameter *>(PopulateSoftmaxParameter(opDef));
    case lite::OpT_Activation:
      break;
    case lite::OpT_Conv2D:
      return reinterpret_cast<OpParameter *>(PopulateConvParameter(opDef));
    case lite::OpT_FusedBatchNorm:
      break;
    case lite::OpT_CaffeBatchNorm:
      break;
    case lite::OpT_BiasAdd:
      break;
    case lite::OpT_Reduce:
      return reinterpret_cast<OpParameter *>(PopulateReduceParameter(opDef));
    case lite::OpT_Pooling:
      return reinterpret_cast<OpParameter *>(PopulatePoolingParam(opDef));
    case lite::OpT_DepthwiseConv2D:
      return reinterpret_cast<OpParameter *>(PopulateConvDwParameter(opDef));
    case lite::OpT_FullConnection:
      return reinterpret_cast<OpParameter *>(PopulateFullconnectionParameter(opDef));
    case lite::OpT_Add:
      break;
    case lite::OpT_Mul:
      break;
    default:
      break;
  }
  return nullptr;
}
}  // namespace mindspore::kernel
