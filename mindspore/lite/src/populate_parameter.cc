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

#include "mindspore/ccsrc/session/anf_runtime_algorithm.h"
#include "ir/primitive_base.h"
#include "mindspore/ccsrc/operator/ops.h"
#include "src/populate_parameter.h"
#include "backend/arm/opclib/op_attribute.h"
#include "backend/arm/opclib/conv_parameter.h"
#include "backend/arm/opclib/pooling.h"
#include "backend/arm/opclib/concat.h"
#include "backend/arm/opclib/fullconnection.h"
#include "backend/arm/opclib/reshape.h"
#include "backend/arm/opclib/softmax.h"
#include "backend/arm/opclib/reduce.h"
#include "backend/arm/opclib/activation.h"
#include "backend/arm/opclib/arithmetic.h"
#include "backend/arm/opclib/fused_batchnorm.h"
#include "backend/arm/opclib/power.h"
<<<<<<< HEAD
#include "backend/arm/opclib/range.h"
#include "backend/arm/opclib/local_response_norm.h"
#include "mindspore/lite/schema/op_generated.h"
#include "mindspore/lite/schema/op_type_generated.h"
#include "backend/arm/opclib/expandDims.h"
#include "backend/arm/opclib/arithmetic_self.h"
=======
#include "schema/anf_ir_generated.h"
#include "src/ops/ops.h"
>>>>>>> change fbs
#include "backend/arm/opclib/arg_min_max.h"
#include "backend/arm/opclib/cast.h"

namespace mindspore::kernel {
<<<<<<< HEAD

ExpandDimsParameter *PopulateExpandDimsParam(const lite::OpDef &opDef){
  auto param = opDef.attr_as_ExpandDims();
  std::unique_ptr<ExpandDimsParameter> parameter(new ExpandDimsParameter);
  parameter->dim = param->dim();
  return parameter.release();
}

PoolingParameter *PopulatePoolingParam(const lite::OpDef &opDef) {
  auto pooling_attr = opDef.attr_as_Pooling();
=======
PoolingParameter *PopulatePoolingParam(const schema::CNode &cNode) {
  auto pooling_primitive = cNode.primitive_as_Pooling();
>>>>>>> change fbs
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
  auto param = cNode.primitive_as_FullConnection();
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
  auto conv_primitive = cNode.primitive_as_Conv2D();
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
  auto conv_primitive = cNode.primitive_as_DepthwiseConv2D();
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

lite::Conv2D *PopulateConv2DPrimitive(const CNodePtr &cnodePtr) {
  flatbuffers::FlatBufferBuilder builder;
  schema::Conv2DBuilder conv2DBuilder(builder);
  auto p = GetCNodePrimitive(cnodePtr);

  auto group = GetValue<int>(p->GetAttr("group"));
  conv2DBuilder.add_group(group);

  auto format = GetValue<int>(p->GetAttr("format"));
  conv2DBuilder.add_format(schema::Format(format));

  auto pad_mode =GetValue<int>(p->GetAttr("pad_mode"));
  conv2DBuilder.add_padMode(schema::PadMode(pad_mode));

  auto pad_list = GetValue<std::vector<int>>(p->GetAttr("pad_list"));
  conv2DBuilder.add_padUp(pad_list.at(0));
  conv2DBuilder.add_padDown(pad_list.at(1));
  conv2DBuilder.add_padLeft(pad_list.at(2));
  conv2DBuilder.add_padRight(pad_list.at(3));

  auto dilation = GetValue<std::vector<int>>(p->GetAttr("dilation"));
  conv2DBuilder.add_dilateH(dilation.at(0));
  conv2DBuilder.add_dilateW(dilation.at(1));

  auto kernel_size = GetValue<std::vector<int>>(p->GetAttr("kernel_size"));
  conv2DBuilder.add_kernelH(kernel_size.at(0));
  conv2DBuilder.add_kernelW(kernel_size.at(1));

   auto stride = GetValue<std::vector<int>>(p->GetAttr("stride"));
  conv2DBuilder.add_strideH(stride.at(2));
  conv2DBuilder.add_strideW(stride.at(3));

  auto out_channel = GetValue<int>(p->GetAttr("out_channel"));
  conv2DBuilder.add_channelOut(out_channel);
  auto conv2DOffset = conv2DBuilder.Finish();
  builder.Finish(conv2DOffset);
  auto *conv2D = flatbuffers::GetRoot<schema::Conv2D>(builder.GetBufferPointer());
  lite::Conv2D *conv2DPrimitive = new lite::Conv2D(schema::Primitive_Conv2D, conv2D);
  return conv2DPrimitive;
}

SoftmaxParameter *PopulateSoftmaxParameter(const schema::CNode &cNode) {
  auto softmax_primitive = cNode.primitive_as_SoftMax();
  std::unique_ptr<SoftmaxParameter> parameter(new SoftmaxParameter);
  parameter->axis_ = softmax_primitive->axis();
  return parameter.release();
}

ReduceParameter *PopulateReduceParameter(const schema::CNode &cNode) {
  std::unique_ptr<ReduceParameter> parameter(new ReduceParameter);
  auto reduce = cNode.primitive_as_Reduce();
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
  auto activation = cNode.primitive_as_Activation();
  parameter->type_ = static_cast<int>(activation->type());
  return parameter.release();
}
FusedBatchNormParameter *PopulateFusedBatchNorm(const schema::CNode &cNode) {
  std::unique_ptr<FusedBatchNormParameter> parameter(new FusedBatchNormParameter);
  auto param = cNode.primitive_as_FusedBatchNorm();
  parameter->epsilon_ = param->epsilon();
  return parameter.release();
}

ArithmeticParameter *PopulateArithmetic(const schema::CNode &cNode) {
  std::unique_ptr<ArithmeticParameter> parameter(new ArithmeticParameter);
  parameter->op_parameter.type = cNode.primitive_type();
  return parameter.release();
}

<<<<<<< HEAD
ArithmeticSelfParameter *PopulateArithmeticSelf(const lite::OpDef &opDef) {
  std::unique_ptr<ArithmeticSelfParameter> parameter(new ArithmeticSelfParameter);
  parameter->op_parameter.type = opDef.attr_type();
  return parameter.release();
}

PowerParameter *PopulatePowerParameter(const lite::OpDef &opDef) {
=======
PowerParameter *PopulatePowerParameter(const schema::CNode &cNode) {
>>>>>>> change fbs
  std::unique_ptr<PowerParameter> parameter(new PowerParameter);
  auto power = cNode.primitive_as_Power();
  parameter->power_ = power->power();
  parameter->scale_ = power->scale();
  parameter->shift_ = power->shift();
  return parameter.release();
}

ArgMinMaxParameter *PopulateArgMinMaxParam(const schema::CNode &cNode) {
  std::unique_ptr<ArgMinMaxParameter> parameter = std::make_unique<ArgMinMaxParameter>();
  auto param = cNode.primitive_as_ArgMax();
  parameter->op_parameter_.type = cNode.primitive_type();
  parameter->axis_ = param->axis();
  parameter->topk_ = param->topK();
  parameter->axis_type_ = param->axisType();
  parameter->out_value_ = param->outMaxValue();
  parameter->keep_dims_ = param->keepDims();
  return parameter.release();
}

CastParameter *PopulateCastParam(const schema::CNode &cNode) {
  std::unique_ptr<CastParameter> parameter = std::make_unique<CastParameter>();
  auto param = cNode.primitive_as_Cast();
  parameter->op_parameter_.type = cNode.primitive_type();
  parameter->src_type_ = param->srcT();
  parameter->dst_type_ = param->dstT();
  return parameter.release();
}

<<<<<<< HEAD
LocalResponseNormParameter *PopulateLocalResponseNormParameter(const lite::OpDef &opDef) {
  auto local_response_norm_attr = opDef.attr_as_LocalResponseNormalization();
  std::unique_ptr<LocalResponseNormParameter> parameter(new LocalResponseNormParameter);
  parameter->depth_radius_ = local_response_norm_attr->depth_radius();
  parameter->bias_ = local_response_norm_attr->bias();
  parameter->alpha_ = local_response_norm_attr->alpha();
  parameter->beta_ = local_response_norm_attr->beta();
  return parameter.release();
}

RangeParameter *PopulateRangeParameter(const lite::OpDef &opDef) {
  auto range_attr = opDef.attr_as_Range();
  std::unique_ptr<RangeParameter> parameter(new RangeParameter);
  parameter->start_ = range_attr->start();
  parameter->limit_ = range_attr->limit();
  parameter->delta_ = range_attr->delta();
  parameter->dType_ = range_attr->dType();
  return parameter.release();
}

OpParameter *PopulateParameter(const lite::OpDef &opDef) {
  auto op_type = opDef.attr_type();
  switch (op_type) {
    case lite::OpT_SoftMax:
      return reinterpret_cast<OpParameter *>(PopulateSoftmaxParameter(opDef));
    case lite::OpT_Activation:
      return reinterpret_cast<OpParameter *>(PopulateActivationParameter(opDef));
    case lite::OpT_Conv2D:
      return reinterpret_cast<OpParameter *>(PopulateConvParameter(opDef));
    case lite::OpT_Reduce:
      return reinterpret_cast<OpParameter *>(PopulateReduceParameter(opDef));
    case lite::OpT_Pooling:
      return reinterpret_cast<OpParameter *>(PopulatePoolingParam(opDef));
    case lite::OpT_DepthwiseConv2D:
      return reinterpret_cast<OpParameter *>(PopulateConvDwParameter(opDef));
    case lite::OpT_FusedBatchNorm:
      return reinterpret_cast<OpParameter *>(PopulateFusedBatchNorm(opDef));
    case lite::OpT_FullConnection:
      return reinterpret_cast<OpParameter *>(PopulateFullconnectionParameter(opDef));
    case lite::OpT_Power:
      return reinterpret_cast<OpParameter *>(PopulatePowerParameter(opDef));
    case lite::OpT_LocalResponseNormalization:
      return reinterpret_cast<OpParameter *>(PopulateLocalResponseNormParameter(opDef));
    case lite::OpT_Range:
      return reinterpret_cast<OpParameter *>(PopulateRangeParameter(opDef));
    case lite::OpT_Mul:
    case lite::OpT_Add:
    case lite::OpT_Sub:
      return reinterpret_cast<OpParameter *>(PopulateArithmetic(opDef));
    case lite::OpT_BiasAdd:
      return reinterpret_cast<OpParameter *>(new ArithmeticParameter());
    case lite::OpT_ExpandDims:
      return reinterpret_cast<OpParameter *>(PopulateExpandDimsParam(opDef));
    case lite::OpT_Abs:
    case lite::OpT_Cos:
    case lite::OpT_Sin:
    case lite::OpT_Exp:
    case lite::OpT_Log:
    case lite::OpT_Square:
    case lite::OpT_Sqrt:
    case lite::OpT_Rsqrt:
    case lite::OpT_LogicalNot:
      return reinterpret_cast<OpParameter *>(PopulateArithmeticSelf(opDef));
    case lite::OpT_ArgMax:
    case lite::OpT_ArgMin:
      return reinterpret_cast<OpParameter *>(PopulateArgMinMaxParam(opDef));
    case lite::OpT_Cast:
      return reinterpret_cast<OpParameter *>(PopulateCastParam(opDef));
=======
OpParameter *PopulateParameter(const schema::CNode &cNode) {
  auto op_type = cNode.primitive_type();
  switch (op_type) {
    case schema::Primitive_SoftMax:
      return reinterpret_cast<OpParameter *>(PopulateSoftmaxParameter(cNode));
    case schema::Primitive_Activation:
      return reinterpret_cast<OpParameter *>(PopulateActivationParameter(cNode));
    case schema::Primitive_Conv2D:
      return reinterpret_cast<OpParameter *>(PopulateConvParameter(cNode));
    case schema::Primitive_Reduce:
      return reinterpret_cast<OpParameter *>(PopulateReduceParameter(cNode));
    case schema::Primitive_Pooling:
      return reinterpret_cast<OpParameter *>(PopulatePoolingParam(cNode));
    case schema::Primitive_DepthwiseConv2D:
      return reinterpret_cast<OpParameter *>(PopulateConvDwParameter(cNode));
    case schema::Primitive_FusedBatchNorm:
      return reinterpret_cast<OpParameter *>(PopulateFusedBatchNorm(cNode));
    case schema::Primitive_FullConnection:
      return reinterpret_cast<OpParameter *>(PopulateFullconnectionParameter(cNode));
    case schema::Primitive_Power:
      return reinterpret_cast<OpParameter *>(PopulatePowerParameter(cNode));
    case schema::Primitive_Mul:
    case schema::Primitive_Add:
    case schema::Primitive_Sub:
      return reinterpret_cast<OpParameter *>(PopulateArithmetic(cNode));
    case schema::Primitive_BiasAdd:
      return reinterpret_cast<OpParameter *>(new ArithmeticParameter());
    case schema::Primitive_ArgMax:
    case schema::Primitive_ArgMin:
      return reinterpret_cast<OpParameter *>(PopulateArgMinMaxParam(cNode));
    case schema::Primitive_Cast:
      return reinterpret_cast<OpParameter *>(PopulateCastParam(cNode));
>>>>>>> change fbs
    default:
      break;
  }
  return nullptr;
}

lite::Primitive *PopulatePrimitive(const CNodePtr &cnodePtr) {
  auto p = GetCNodePrimitive(cnodePtr);
  if (IsPrimitiveCNode(cnodePtr, prim::kPrimConv2D)) {
    return PopulateConv2DPrimitive(cnodePtr);
  }
  return nullptr;
}
}  // namespace mindspore::kernel
