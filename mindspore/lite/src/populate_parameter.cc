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

#include "ir/anf.h"
#include "operator/ops.h"
#include "backend/arm/opclib/conv_parameter.h"
#include "backend/arm/opclib/pooling.h"
#include "backend/arm/opclib/fullconnection.h"
#include "backend/arm/opclib/softmax.h"
#include "backend/arm/opclib/reduce.h"
#include "backend/arm/opclib/activation.h"
#include "backend/arm/opclib/arithmetic.h"
#include "backend/arm/opclib/fused_batchnorm.h"
#include "backend/arm/opclib/power.h"
#include "backend/arm/opclib/range.h"
#include "backend/arm/opclib/local_response_norm.h"
#include "backend/arm/opclib/expandDims.h"
#include "backend/arm/opclib/arithmetic_self.h"
#include "schema/anf_ir_generated.h"
#include "backend/arm/opclib/arg_min_max.h"
#include "backend/arm/opclib/cast.h"
#include "utils/log_adapter.h"

namespace mindspore::kernel {
ExpandDimsParameter *PopulateExpandDimsParam(const schema::CNode &cNode){
  auto param = cNode.primitive()->value_as_ExpandDims();
  std::unique_ptr<ExpandDimsParameter> parameter(new ExpandDimsParameter);
  parameter->dim = param->dim();
  return parameter.release();
}

PoolingParameter *PopulatePoolingParam(const schema::CNode &cNode) {
  auto pooling_primitive = cNode.primitive()->value_as_Pooling();
  std::unique_ptr<PoolingParameter> parameter(new PoolingParameter);
  parameter->global_ = pooling_primitive->global();
  parameter->window_w_ = pooling_primitive->windowW();
  parameter->window_h_ = pooling_primitive->windowH();
  // todo format
  std::string pad_same = "pad_same";
  std::string pad_valid = "pad_valid";
  std::string pad_caffe = "pad_caffe";
  auto pad_mode = pooling_primitive->padMode();
  switch (pad_mode) {
    case schema::PadMode_NOTSET:
      break;
    case schema::PadMode_SAME:
      memcpy(parameter->pad_mode_, pad_same.c_str(), (pad_same.length() + 1) * sizeof(char));
      break;
    case schema::PadMode_VALID:
      memcpy(parameter->pad_mode_, pad_valid.c_str(), (pad_valid.length() + 1) * sizeof(char));
      break;
    case schema::PadMode_CAFFE:
      memcpy(parameter->pad_mode_, pad_caffe.c_str(), (pad_caffe.length() + 1) * sizeof(char));
      break;
    default:
      break;
  }

  parameter->pad_u_ = pooling_primitive->padUp();
  parameter->pad_d_ = pooling_primitive->padDown();
  parameter->pad_l_ = pooling_primitive->padLeft();
  parameter->pad_r_ = pooling_primitive->padRight();
  parameter->stride_w_ = pooling_primitive->strideW();
  parameter->stride_h_ = pooling_primitive->strideH();
  std::string max_pool = "max_pool";
  std::string avg_pool = "avg_pool";
  auto pool_mode = pooling_primitive->poolingMode();
  switch (pool_mode) {
    case schema::PoolMode_MAX_POOLING:
      memcpy(parameter->pool_mode_, max_pool.c_str(), (max_pool.length() + 1) * sizeof(char));
      break;
    case schema::PoolMode_MEAN_POOLING:
      memcpy(parameter->pool_mode_, avg_pool.c_str(), (avg_pool.length() + 1) * sizeof(char));
      break;
    default:
      break;
  }
  std::string round_floor = "round_floor";
  std::string round_ceil = "round_ceil";
  auto round_mode = pooling_primitive->roundMode();
  switch (round_mode) {
    case schema::RoundMode_FLOOR:
      memcpy(parameter->round_mode_, round_floor.c_str(), (round_floor.length() + 1) * sizeof(char));
      break;
    case schema::RoundMode_CEIL:
      memcpy(parameter->round_mode_, round_ceil.c_str(), (round_ceil.length() + 1) * sizeof(char));
      break;
    default:
      break;
  }

  return parameter.release();
}

FullconnectionParameter *PopulateFullconnectionParameter(const schema::CNode &cNode) {
  auto param = cNode.primitive()->value_as_FullConnection();
  std::unique_ptr<FullconnectionParameter> parameter(new FullconnectionParameter);
  parameter->b_transpose_ = true;
  parameter->a_transpose_ = false;
  parameter->has_bias_ = param->hasBias();
  parameter->minf_ = -FLT_MAX;
  parameter->maxf_ = FLT_MAX;
  return parameter.release();
}

ConvParameter *PopulateConvParameter(const schema::CNode &cNode) {
  std::unique_ptr<ConvParameter> parameter(new ConvParameter);
  auto conv_primitive = cNode.primitive()->value_as_Conv2D();
  parameter->kernel_h_ = conv_primitive->kernelH();
  parameter->kernel_w_ = conv_primitive->kernelW();
  // todo format, group
  parameter->stride_h_ = conv_primitive->strideH();
  parameter->stride_w_ = conv_primitive->strideW();
  std::string pad_same = "pad_same";
  std::string pad_valid = "pad_valid";
  std::string pad_caffe = "pad_caffe";
  auto pad_mode = conv_primitive->padMode();
  switch (pad_mode) {
    case schema::PadMode_NOTSET:
      break;
    case schema::PadMode_SAME:
      memcpy(parameter->pad_mode_, pad_same.c_str(), (pad_same.length() + 1) * sizeof(char));
      break;
    case schema::PadMode_VALID:
      memcpy(parameter->pad_mode_, pad_valid.c_str(), (pad_valid.length() + 1) * sizeof(char));
      break;
    case schema::PadMode_CAFFE:
      memcpy(parameter->pad_mode_, pad_caffe.c_str(), (pad_caffe.length() + 1) * sizeof(char));
      break;
    default:
      break;
  }
  // todo pad up, down , left, right
  parameter->pad_h_ = conv_primitive->padUp();
  parameter->pad_w_ = conv_primitive->padLeft();
  parameter->dilation_h_ = conv_primitive->dilateH();
  parameter->dilation_w_ = conv_primitive->dilateW();
  std::string no_act = "no_act";
  std::string relu = "relu";
  std::string sigmoid = "sigmoid";
  std::string relu6 = "relu6";
  std::string elu = "elu";
  std::string leaky_relu = "leaky_relu";
  std::string abs = "abs";
  std::string relu1 = "relu1";
  std::string softsign = "softsign";
  std::string softplus = "softplus";
  std::string tanh = "tanh";
  std::string selu = "selu";
  std::string hswish = "hswish";
  std::string hsigmoid = "hsigmoid";
  std::string thresholdrelu = "thresholdrelu";
  std::string linear = "linear";
  std::string unknown = "unknown";
  auto act_type = conv_primitive->activationType();
  switch (act_type) {
    case schema::ActivationType_NO_ACTIVATION:
      memcpy(parameter->act_type_, no_act.c_str(), (no_act.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_RELU:
      memcpy(parameter->act_type_, relu.c_str(), (relu.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_SIGMOID:
      memcpy(parameter->act_type_, sigmoid.c_str(), (sigmoid.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_RELU6:
      memcpy(parameter->act_type_, relu6.c_str(), (relu6.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_ELU:
      memcpy(parameter->act_type_, elu.c_str(), (elu.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_LEAKY_RELU:
      memcpy(parameter->act_type_, leaky_relu.c_str(), (leaky_relu.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_ABS:
      memcpy(parameter->act_type_, abs.c_str(), (abs.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_RELU1:
      memcpy(parameter->act_type_, relu1.c_str(), (relu1.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_SOFTSIGN:
      memcpy(parameter->act_type_, softsign.c_str(), (softsign.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_SOFTPLUS:
      memcpy(parameter->act_type_, softplus.c_str(), (softplus.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_TANH:
      memcpy(parameter->act_type_, tanh.c_str(), (tanh.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_SELU:
      memcpy(parameter->act_type_, selu.c_str(), (selu.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_HSWISH:
      memcpy(parameter->act_type_, hswish.c_str(), (hswish.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_HSIGMOID:
      memcpy(parameter->act_type_, hsigmoid.c_str(), (hsigmoid.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_THRESHOLDRELU:
      memcpy(parameter->act_type_, thresholdrelu.c_str(), (thresholdrelu.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_LINEAR:
      memcpy(parameter->act_type_, linear.c_str(), (linear.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_UNKNOW:
      memcpy(parameter->act_type_, unknown.c_str(), (unknown.length() + 1) * sizeof(char));
      break;
    default:
      break;
  }
  return parameter.release();
}

ConvParameter *PopulateConvDwParameter(const schema::CNode &cNode) {
  std::unique_ptr<ConvParameter> parameter(new ConvParameter);
  auto conv_primitive = cNode.primitive()->value_as_DepthwiseConv2D();
  parameter->kernel_h_ = conv_primitive->kernelH();
  parameter->kernel_w_ = conv_primitive->kernelW();
  // todo format, group
  parameter->stride_h_ = conv_primitive->strideH();
  parameter->stride_w_ = conv_primitive->strideW();
  std::string pad_same = "pad_same";
  std::string pad_valid = "pad_valid";
  std::string pad_caffe = "pad_caffe";
  auto pad_mode = conv_primitive->padMode();
  switch (pad_mode) {
    case schema::PadMode_NOTSET:
      break;
    case schema::PadMode_SAME:
      memcpy(parameter->pad_mode_, pad_same.c_str(), (pad_same.length() + 1) * sizeof(char));
      break;
    case schema::PadMode_VALID:
      memcpy(parameter->pad_mode_, pad_valid.c_str(), (pad_valid.length() + 1) * sizeof(char));
      break;
    case schema::PadMode_CAFFE:
      memcpy(parameter->pad_mode_, pad_caffe.c_str(), (pad_caffe.length() + 1) * sizeof(char));
      break;
    default:
      break;
  }
  // todo pad up, down , left, right
  parameter->pad_h_ = conv_primitive->padUp();
  parameter->pad_w_ = conv_primitive->padLeft();
  parameter->dilation_h_ = conv_primitive->dilateH();
  parameter->dilation_w_ = conv_primitive->dilateW();
  std::string no_act = "no_act";
  std::string relu = "relu";
  std::string sigmoid = "sigmoid";
  std::string relu6 = "relu6";
  std::string elu = "elu";
  std::string leaky_relu = "leaky_relu";
  std::string abs = "abs";
  std::string relu1 = "relu1";
  std::string softsign = "softsign";
  std::string softplus = "softplus";
  std::string tanh = "tanh";
  std::string selu = "selu";
  std::string hswish = "hswish";
  std::string hsigmoid = "hsigmoid";
  std::string thresholdrelu = "thresholdrelu";
  std::string linear = "linear";
  std::string unknown = "unknown";
  auto act_type = conv_primitive->activationType();
  switch (act_type) {
    case schema::ActivationType_NO_ACTIVATION:
      memcpy(parameter->act_type_, no_act.c_str(), (no_act.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_RELU:
      memcpy(parameter->act_type_, relu.c_str(), (relu.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_SIGMOID:
      memcpy(parameter->act_type_, sigmoid.c_str(), (sigmoid.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_RELU6:
      memcpy(parameter->act_type_, relu6.c_str(), (relu6.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_ELU:
      memcpy(parameter->act_type_, elu.c_str(), (elu.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_LEAKY_RELU:
      memcpy(parameter->act_type_, leaky_relu.c_str(), (leaky_relu.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_ABS:
      memcpy(parameter->act_type_, abs.c_str(), (abs.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_RELU1:
      memcpy(parameter->act_type_, relu1.c_str(), (relu1.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_SOFTSIGN:
      memcpy(parameter->act_type_, softsign.c_str(), (softsign.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_SOFTPLUS:
      memcpy(parameter->act_type_, softplus.c_str(), (softplus.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_TANH:
      memcpy(parameter->act_type_, tanh.c_str(), (tanh.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_SELU:
      memcpy(parameter->act_type_, selu.c_str(), (selu.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_HSWISH:
      memcpy(parameter->act_type_, hswish.c_str(), (hswish.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_HSIGMOID:
      memcpy(parameter->act_type_, hsigmoid.c_str(), (hsigmoid.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_THRESHOLDRELU:
      memcpy(parameter->act_type_, thresholdrelu.c_str(), (thresholdrelu.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_LINEAR:
      memcpy(parameter->act_type_, linear.c_str(), (linear.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_UNKNOW:
      memcpy(parameter->act_type_, unknown.c_str(), (unknown.length() + 1) * sizeof(char));
      break;
    default:
      break;
  }
  return parameter.release();
}

SoftmaxParameter *PopulateSoftmaxParameter(const schema::CNode &cNode) {
  auto softmax_primitive = cNode.primitive()->value_as_SoftMax();
  std::unique_ptr<SoftmaxParameter> parameter(new SoftmaxParameter);
  parameter->axis_ = softmax_primitive->axis();
  return parameter.release();
}

ReduceParameter *PopulateReduceParameter(const schema::CNode &cNode) {
  std::unique_ptr<ReduceParameter> parameter(new ReduceParameter);
  auto reduce = cNode.primitive()->value_as_Reduce();
  parameter->keep_dims_ = reduce->keepDims();
  auto axisVector = reduce->axes();
  int i = 0;
  //  for (auto iter = axisVector->begin(); iter != axisVector->end(); iter++) {
  //    parameter->axes_[i++] = *iter;
  //  }
  parameter->num_axes_ = 0;  // axisVector->size();
  parameter->mode_ = static_cast<int>(reduce->mode());
  return parameter.release();
}

ActivationParameter *PopulateActivationParameter(const schema::CNode &cNode) {
  std::unique_ptr<ActivationParameter> parameter(new ActivationParameter);
  auto activation = cNode.primitive()->value_as_Activation();
  parameter->type_ = static_cast<int>(activation->type());
  return parameter.release();
}
FusedBatchNormParameter *PopulateFusedBatchNorm(const schema::CNode &cNode) {
  std::unique_ptr<FusedBatchNormParameter> parameter(new FusedBatchNormParameter);
  auto param = cNode.primitive()->value_as_FusedBatchNorm();
  parameter->epsilon_ = param->epsilon();
  return parameter.release();
}

ArithmeticParameter *PopulateArithmetic(const schema::CNode &cNode) {
  std::unique_ptr<ArithmeticParameter> parameter(new ArithmeticParameter);
  parameter->op_parameter.type = cNode.primitive()->value_type();
  return parameter.release();
}

ArithmeticSelfParameter *PopulateArithmeticSelf(const schema::CNode &cNode) {
  std::unique_ptr<ArithmeticSelfParameter> parameter(new ArithmeticSelfParameter);
  parameter->op_parameter.type = cNode.primitive()->value_type();
  return parameter.release();
}

PowerParameter *PopulatePowerParameter(const schema::CNode &cNode) {
  std::unique_ptr<PowerParameter> parameter(new PowerParameter);
  auto power = cNode.primitive()->value_as_Power();
  parameter->power_ = power->power();
  parameter->scale_ = power->scale();
  parameter->shift_ = power->shift();
  return parameter.release();
}

ArgMinMaxParameter *PopulateArgMinMaxParam(const schema::CNode &cNode) {
  std::unique_ptr<ArgMinMaxParameter> parameter = std::make_unique<ArgMinMaxParameter>();
  auto param = cNode.primitive()->value_as_ArgMax();
  parameter->op_parameter_.type = cNode.primitive()->value_type();
  parameter->axis_ = param->axis();
  parameter->topk_ = param->topK();
  parameter->axis_type_ = param->axisType();
  parameter->out_value_ = param->outMaxValue();
  parameter->keep_dims_ = param->keepDims();
  return parameter.release();
}

CastParameter *PopulateCastParam(const schema::CNode &cNode) {
  std::unique_ptr<CastParameter> parameter = std::make_unique<CastParameter>();
  auto param = cNode.primitive()->value_as_Cast();
  parameter->op_parameter_.type = cNode.primitive()->value_type();
  parameter->src_type_ = param->srcT();
  parameter->dst_type_ = param->dstT();
  return parameter.release();
}

LocalResponseNormParameter *PopulateLocalResponseNormParameter(const schema::CNode &cNode) {
  auto local_response_norm_attr = cNode.primitive()->value_as_LocalResponseNormalization();
  std::unique_ptr<LocalResponseNormParameter> parameter(new LocalResponseNormParameter);
  parameter->depth_radius_ = local_response_norm_attr->depth_radius();
  parameter->bias_ = local_response_norm_attr->bias();
  parameter->alpha_ = local_response_norm_attr->alpha();
  parameter->beta_ = local_response_norm_attr->beta();
  return parameter.release();
}

RangeParameter *PopulateRangeParameter(const schema::CNode &cNode) {
  auto range_attr = cNode.primitive()->value_as_Range();
  std::unique_ptr<RangeParameter> parameter(new RangeParameter);
  parameter->start_ = range_attr->start();
  parameter->limit_ = range_attr->limit();
  parameter->delta_ = range_attr->delta();
  parameter->dType_ = range_attr->dType();
  return parameter.release();
}

OpParameter *PopulateCeilParameter(const schema::CNode &cNode) {
  std::unique_ptr<OpParameter> parameter = std::make_unique<OpParameter>();
  parameter->type = cNode.primitive()->value_type();
  return parameter.release();
}

ConcatParameter *PopulateConcatParameter(const schema::CNode &cNode) {
  std::unique_ptr<ConcatParameter> parameter = std::make_unique<ConcatParameter>();
  parameter->op_parameter_.type = cNode.primitive()->value_type();
  auto param = cNode.primitive()->value_as_Concat();
  parameter->axis_ = param->axis();
  return parameter.release();
}

OpParameter *PopulateParameter(const schema::CNode *cNode) {
  MS_EXCEPTION_IF_NULL(cNode);
  auto op_type = cNode->primitive()->value_type();
  switch (op_type) {
    case schema::PrimitiveType_SoftMax:
      return reinterpret_cast<OpParameter *>(PopulateSoftmaxParameter(*cNode));
    case schema::PrimitiveType_Activation:
      return reinterpret_cast<OpParameter *>(PopulateActivationParameter(*cNode));
    case schema::PrimitiveType_Conv2D:
      return reinterpret_cast<OpParameter *>(PopulateConvParameter(*cNode));
    case schema::PrimitiveType_Reduce:
      return reinterpret_cast<OpParameter *>(PopulateReduceParameter(*cNode));
    case schema::PrimitiveType_Pooling:
      return reinterpret_cast<OpParameter *>(PopulatePoolingParam(*cNode));
    case schema::PrimitiveType_DepthwiseConv2D:
      return reinterpret_cast<OpParameter *>(PopulateConvDwParameter(*cNode));
    case schema::PrimitiveType_FusedBatchNorm:
      return reinterpret_cast<OpParameter *>(PopulateFusedBatchNorm(*cNode));
    case schema::PrimitiveType_FullConnection:
      return reinterpret_cast<OpParameter *>(PopulateFullconnectionParameter(*cNode));
    case schema::PrimitiveType_Power:
      return reinterpret_cast<OpParameter *>(PopulatePowerParameter(*cNode));
    case schema::PrimitiveType_LocalResponseNormalization:
      return reinterpret_cast<OpParameter *>(PopulateLocalResponseNormParameter(*cNode));
    case schema::PrimitiveType_Range:
      return reinterpret_cast<OpParameter *>(PopulateRangeParameter(*cNode));
    case schema::PrimitiveType_Mul:
    case schema::PrimitiveType_Add:
    case schema::PrimitiveType_Sub:
      return reinterpret_cast<OpParameter *>(PopulateArithmetic(*cNode));
    case schema::PrimitiveType_BiasAdd:
      return reinterpret_cast<OpParameter *>(new ArithmeticParameter());
    case schema::PrimitiveType_ExpandDims:
      return reinterpret_cast<OpParameter *>(PopulateExpandDimsParam(*cNode));
    case schema::PrimitiveType_Abs:
    case schema::PrimitiveType_Cos:
    case schema::PrimitiveType_Sin:
    case schema::PrimitiveType_Exp:
    case schema::PrimitiveType_Log:
    case schema::PrimitiveType_Square:
    case schema::PrimitiveType_Sqrt:
    case schema::PrimitiveType_Rsqrt:
    case schema::PrimitiveType_LogicalNot:
      return reinterpret_cast<OpParameter *>(PopulateArithmeticSelf(*cNode));
    case schema::PrimitiveType_ArgMax:
    case schema::PrimitiveType_ArgMin:
      return reinterpret_cast<OpParameter *>(PopulateArgMinMaxParam(*cNode));
    case schema::PrimitiveType_Cast:
      return reinterpret_cast<OpParameter *>(PopulateCastParam(*cNode));
    case schema::PrimitiveType_ExpandDims:
      return reinterpret_cast<OpParameter *>(PopulateExpandDimsParam(*cNode));
    case schema::PrimitiveType_Ceil:
      return reinterpret_cast<OpParameter *>(PopulateCeilParameter(*cNode));
    case schema::PrimitiveType_Concat:
      return reinterpret_cast<OpParameter *>(PopulateConcatParameter(*cNode));
    default:
      break;
  }
  return nullptr;
}

ConvParameter *PopulateConvParameter(const CNodePtr &cnodePtr) {
//  std::unique_ptr<ConvParameter> parameter(new ConvParameter);
//  auto p = GetCNodePrimitive(cnodePtr);
//
//  auto group = GetValue<int>(p->GetAttr("group"));
//  parameter->group_ = group;
//
//  auto format = GetValue<std::string>(p->GetAttr("format"));
//  memcpy(parameter->format_, format.c_str(), (format.length() + 1) * sizeof(char));
//
//  auto pad_list = GetValue<std::vector<int>>(p->GetAttr("pad_list"));
//  parameter->pad_h_ = pad_list.at(0);  // pad_list[0];
//  parameter->pad_w_ = pad_list.at(2);  // pad_list[2];
//
//  auto dilation = GetValue<std::vector<int>>(p->GetAttr("dilation"));
//  parameter->dilation_h_ = dilation.at(0);  // dilation[0];
//  parameter->dilation_w_ = dilation.at(1);  // dilation[1];
//
//  auto kernel_size = GetValue<std::vector<int>>(p->GetAttr("kernel_size"));
//  parameter->kernel_h_ = kernel_size.at(0);  // kernel_size[0];
//  parameter->kernel_w_ = kernel_size.at(1);  // kernel_size[1];
//
//  auto stride = GetValue<std::vector<int>>(p->GetAttr("stride"));
//  parameter->stride_h_ = stride.at(2);  // stride[2];
//  parameter->stride_w_ = stride.at(3);  // stride[3];
//
//  auto out_channel = GetValue<int>(p->GetAttr("out_channel"));
//  parameter->output_channel_ = out_channel;
//
//  auto pad_mode =GetValue<std::string>(p->GetAttr("pad_mode"));
//  memcpy(parameter->pad_mode_, pad_mode.c_str(), (pad_mode.length() + 1) * sizeof(char));
//  return parameter.release();
  return nullptr;
}

OpParameter *PopulateParameter(const CNodePtr &cnodePtr) {
  auto p = GetCNodePrimitive(cnodePtr);
  if (IsPrimitiveCNode(cnodePtr, prim::kPrimConv2D)) {
    return reinterpret_cast<OpParameter *>(PopulateConvParameter(cnodePtr));
  }
  return nullptr;
}
}  // namespace mindspore::kernel
