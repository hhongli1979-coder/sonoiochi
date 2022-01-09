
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

#include "src/expression/ops.h"
#include <numeric>
#include "src/expression/ops_utils.h"
#include "src/expression/param.h"
#include "src/expression/cfg.h"
#include "src/expression/sequential.h"
#include "nnacl/conv_parameter.h"
#include "nnacl/matmul_parameter.h"
#include "nnacl/reduce_parameter.h"
#include "nnacl/batchnorm_parameter.h"
#include "nnacl/fp32_grad/batch_norm.h"
#include "nnacl/fp32/activation_fp32.h"
#include "nnacl/arithmetic.h"
#include "nnacl/reshape_parameter.h"
namespace mindspore {
namespace lite {

ReshapeM::ReshapeM(const std::vector<int> &shape) : Node() {
  auto op_param = malloc(sizeof(ReshapeParameter));
  if (op_param == nullptr) {
    MS_LOG(ERROR) << " cannot allocate ReshapeParameter";
    return;
  }
  expr()->SetSize(2);
  SetOpParam(op_param);
  set_primitive(schema::PrimitiveType_Reshape);

  ReshapeParameter *reshape_param = reinterpret_cast<ReshapeParameter *>(opParam_.get());
  reshape_param->shape_dim_ = shape.size();
  for (int i =0; i < reshape_param->shape_dim_; i++) {
    reshape_param->shape_[i] = shape.at(i);
  }
  Node::CreateConstTensor(1, {static_cast<int32_t>(shape.size())}, kNumberTypeInt32, KHWC, "shape", shape.data());
  set_name(UniqueName("Reshape"));
}

ReshapeM::ReshapeM(OpParameter *param) {
  SetOpParam(param);
  set_primitive(schema::PrimitiveType_Reshape);
  ReshapeParameter *reshape_param = reinterpret_cast<ReshapeParameter *>(param);
  std::vector<int> shape;
  for (int i = 0; i < reshape_param->shape_dim_; i++) {
    shape.push_back(reshape_param->shape_[i]);
  }
  expr()->SetSize(2);
  Node::CreateConstTensor(1, {static_cast<int32_t>(shape.size())}, kNumberTypeInt32, KHWC, "shape", shape.data());
  set_name(UniqueName("Reshape"));
}

AddM::AddM() {
  auto op_param = malloc(sizeof(ArithmeticParameter));
  if (op_param == nullptr) {
    MS_LOG(ERROR) << " cannot allocate ActivationParameter";
    return;
  }
  SetOpParam(op_param);
  expr()->SetSize(2);
  set_primitive(schema::PrimitiveType_AddFusion);
  set_name(UniqueName("Add"));
}

std::vector<EXPR *> AddM::Grad(EXPR *yt) {
  // auto input_num = InputsNum();
  // MS_ASSERT(input_num != 2);

  auto shpae_of_x = input(0)->dims();
  auto shpae_of_y = input(1)->dims();
  auto reduce_dx = yt;
  auto reduce_dy = yt;
  auto rx = (BroadcastGradientArgs(shpae_of_x, shpae_of_y))();
  if (rx[0].size()) {
    auto reduce_sum = NN::ReduceSum(false, rx[0]);
    reduce_dx = (*reduce_sum)({reduce_dx}).front();
    auto reshape = NN::Reshape(shpae_of_x);
    reduce_dx = (*reshape)({reduce_dx}).front();
  }
  if (rx[1].size()) {
    auto reduce_sum = NN::ReduceSum(false, rx[1]);
    reduce_dy = (*reduce_sum)({reduce_dy}).front();
    auto reshape = NN::Reshape(shpae_of_y);
    reduce_dy = (*reshape)({reduce_dy}).front();
  }
  std::vector<EXPR *> out = {reduce_dx, reduce_dy};
  return out;
}

ActM::ActM(schema::ActivationType type) {
  auto op_param = malloc(sizeof(ActivationParameter));
   if (op_param == nullptr) {
    MS_LOG(ERROR) << " cannot allocate ActivationParameter";
    return;
  }
  SetOpParam(op_param);
  set_primitive(schema::PrimitiveType_Activation);
  ActivationParameter *act_param = reinterpret_cast<ActivationParameter *>(opParam_.get());
  act_param->type_ = type;
  act_param->alpha_ = 0.f;
  act_param->min_val_ = 0.f;
  act_param->max_val_ = 0.f;
}

std::vector<EXPR *> ActM::Grad(EXPR *yt) {
  auto actGrad = new Node();
  actGrad->CloneOpParam<ActivationParameter>(opParam_);
  actGrad->set_primitive(schema::PrimitiveType_ActivationGrad);
  actGrad->set_name(name() + "/actGrad");
  auto param = reinterpret_cast<ActivationParameter *>(actGrad->OpParam());
  EXPR *ag = nullptr;
  actGrad->expr()->SetSize(2);
  if ((param->type_ == schema::ActivationType_SIGMOID) ||
      (param->type_ == schema::ActivationType_TANH)) {
    ag = (*actGrad)({output(0), yt}).front();
  } else if ((param->type_ == schema::ActivationType_HSWISH) ||
             (param->type_ == schema::ActivationType_HSIGMOID) ||
             (param->type_ == schema::ActivationType_RELU6)) {
    ag = (*actGrad)({yt, input(0)}).front();
  } else if (param->type_ == schema::ActivationType_GELU) {
    actGrad->expr()->SetSize(3);
    ag = (*actGrad)({yt, input(0), output(0)}).front();
  } else {
    ag = (*actGrad)({yt, output(0)}).front();
  }
  std::vector<EXPR *> res = {ag};
  return res;
}

BatchNorm2dM::BatchNorm2dM(int outp, float momentum, float epsilon) {
  auto op_param = malloc(sizeof(BatchNormParameter));
  if (op_param == nullptr) {
    MS_LOG(ERROR) << " cannot allocate BatchNormParameter";
    return;
  }
  expr()->SetSize(5);
  set_name(UniqueName("BatchNorm2D"));
  auto bn_param = reinterpret_cast<BatchNormParameter *>(op_param);
  bn_param->channel_ = outp;
  bn_param->momentum_ = momentum;
  bn_param->epsilon_ = epsilon;
  SetOpParam(op_param);
  set_primitive(schema::PrimitiveType_BatchNorm);
  std::vector<int> dims = {outp};
  auto scale = Node::CreateWeights(1, dims, kNumberTypeFloat32, KHWC, "scale");
  scale->data()->Fill(Param::Mode::ONES);
  AddLearn(scale);
  auto offset =  Node::CreateWeights(2, dims, kNumberTypeFloat32, KHWC, "offset");
  offset->data()->Fill(Param::Mode::ZEROS);
  AddLearn(offset);
  auto mean = Node::CreateWeights(3, dims, kNumberTypeFloat32, KHWC, "mean");
  mean->data()->Fill(Param::Mode::ZEROS);
  auto var =  Node::CreateWeights(4, dims, kNumberTypeFloat32, KHWC, "var");
  var->data()->Fill(Param::Mode::ONES);
  EXPR e(this);
  // gamma
  expr_.emplace_back(e);
  // offset
  expr_.emplace_back(e);
  // current mean
  expr_.emplace_back(e);
  // current variance
  expr_.emplace_back(e);
}

BatchNorm2dGradM::BatchNorm2dGradM(BatchNorm2dM &bn_node) : Node() {
  auto op_param = malloc(sizeof(BNGradParameter));
  if (op_param == nullptr) {
    MS_LOG(ERROR) << " cannot allocate BNGradParameter";
    return;
  }
  expr()->SetSize(6);
  set_name(bn_node.name() + "/bnGrad");
  auto bn_grad_param = reinterpret_cast<BNGradParameter *>(op_param);
  auto bn_param = reinterpret_cast<const BatchNormParameter *>(bn_node.OpParam());
  bn_grad_param->epsilon_ = bn_param->epsilon_;
  SetOpParam(op_param);
  set_primitive(schema::PrimitiveType_BatchNormGrad);
  EXPR e(this);
  // Dgamma
  expr_.emplace_back(e);
  // Doffset
  expr_.emplace_back(e);
}

std::vector<EXPR *> BatchNorm2dM::Grad(EXPR *yt) {
  auto bn_grad_node = new BatchNorm2dGradM(*this);
  auto bn_grad = (*bn_grad_node)({yt, input(0), output(1), output(3), output(4), output(2)});
  return bn_grad;
}


ConvM::ConvM(const ConvConfig &cfg) :Node() {
  auto op_param = malloc(sizeof(ConvParameter));
  if (op_param == nullptr) {
    MS_LOG(ERROR) << " cannot allocate ConvParameter";
    return;
  }
  SetOpParam(op_param);
  ConvParameter *conv_param = reinterpret_cast<ConvParameter *>(opParam_.get());
  conv_param->input_channel_ = cfg.in_channel_;
  conv_param->output_channel_ = cfg.out_channel_;
  conv_param->kernel_h_ = cfg.kernel_size_[0];
  conv_param->kernel_w_ = cfg.kernel_size_[1];
  conv_param->stride_h_ = cfg.stride_[0];
  conv_param->stride_w_ = cfg.stride_[1];
  conv_param->pad_mode_ = cfg.pad_mode_;
  conv_param->pad_u_ = cfg.padding_[0];
  conv_param->pad_d_ = cfg.padding_[1];
  conv_param->pad_l_ = cfg.padding_[2];
  conv_param->pad_r_ = cfg.padding_[3];
  conv_param->dilation_h_ = cfg.dilation_[0];
  conv_param->dilation_w_ = cfg.dilation_[1];
  conv_param->group_ = cfg.group_;
  Init();
  Param::Mode mode = Param::String2Enum(cfg.weight_init_);
  auto weight_data = input(1)->node()->data();
  weight_data->Fill(mode);
}

void ConvM::CreateWeight() {
  ConvParameter *conv_param = reinterpret_cast<ConvParameter *>(opParam_.get());
  std::vector<int> dims = {conv_param->output_channel_, conv_param->kernel_h_,
                           conv_param->kernel_w_, conv_param->input_channel_};
  auto node = Node::CreateWeights(1, dims, kNumberTypeFloat32, KHWC, "weights");
  AddLearn(node);
}

void ConvM::LoadTensors(const std::vector<const schema::Tensor *> value_tensors) {
  auto tensor = value_tensors.at(0);
  auto data = value_tensors.at(0)->data();
  auto weights = input(1)->node();

  weights->set_name(tensor->name()->str());
  auto weight_data = weights->data();
  weight_data->Copy(data->data(), data->size());
}

std::vector<EXPR *> ConvM::Grad(EXPR *yt) {
  // Generate Input Grad
  auto inGrad = new ConvInputGradM(*this);
  auto ig = (*inGrad)({yt, input(1), inGrad->input(2)});
  // Execution Control Flow !
  auto depend = NN::Depend();
  auto de = (*depend)({inGrad->expr()});
  // Generate Filter Grad
  auto filterGrad = new ConvFilterGradM(*this);
  auto fg = (*filterGrad)({yt, input(0), filterGrad->input(2), de[0]});
  std::vector<EXPR *> res = {ig[0], fg[0]};
  return res;
}

ConvInputGradM::ConvInputGradM(ConvM &conv_node) : Node() {
  CloneOpParam<ConvParameter>(conv_node.OpParam());
  set_primitive(schema::PrimitiveType_Conv2DBackpropInputFusion);
  set_name(conv_node.name() + "/conv2DBackpropInput");
  expr()->SetSize(3);
  auto x = conv_node.input(0);
  CreateConstTensor(2, {static_cast<int32_t>(x->dims().size())}, kNumberTypeInt32, KHWC, "shape", x->dims().data());
}

ConvFilterGradM::ConvFilterGradM(ConvM &conv_node) : Node() {
  CloneOpParam<ConvParameter>(conv_node.OpParam());
  set_primitive(schema::PrimitiveType_Conv2DBackpropFilterFusion);
  set_name(conv_node.name() + "/conv2DBackpropFilter");
  expr()->SetSize(4);
  auto w = conv_node.input(1);
  CreateConstTensor(2, {static_cast<int32_t>(w->dims().size())}, kNumberTypeInt32, KHWC, "shape", w->dims().data());
}

DenseM::DenseM(int in, int out, bool has_bias) : Node() {
  auto op_param = malloc(sizeof(MatMulParameter));
  if (op_param == nullptr) {
    MS_LOG(ERROR) << " cannot allocate MatMulParameter";
    return;
  }
  set_name(UniqueName("Dense"));
  SetOpParam(op_param);
  auto param = reinterpret_cast<MatMulParameter *>(opParam_.get());
  param->row_ = out;
  param->col_ = in;
  param->a_transpose_ = false;
  param->b_transpose_ = true;
  Init();
  auto weights_data = input(1)->node()->data();
  Param::Mode mode = Param::UNIFORM;
  weights_data->Fill(mode);
}
void DenseM::CreateWeights() {
  auto param = reinterpret_cast<MatMulParameter *>(opParam_.get());
  std::vector<int> dims = {param->row_, param->col_};
  auto node = Node::CreateWeights(1, dims, kNumberTypeFloat32, KHWC, "weights");
  AddLearn(node);
}

std::vector<EXPR *> DenseM::Grad(EXPR *yt) {
  auto src_param = reinterpret_cast<MatMulParameter *>(opParam_.get());
  bool ta = src_param->a_transpose_;
  bool tb = src_param->b_transpose_;

  // dx grad op
  auto dxGrad = new Node();
  dxGrad->CloneOpParam<MatMulParameter>(opParam_);
  dxGrad->set_primitive(schema::PrimitiveType_MatMul);
  auto dxGradParam = reinterpret_cast<MatMulParameter *>(dxGrad->OpParam());
  dxGradParam->a_transpose_ = (ta && tb);
  dxGradParam->b_transpose_ = (ta || !tb);
  dxGrad->set_name(name() + "/dxGrad");
  EXPR *dx = nullptr;
  if (ta) {
    dx = (*dxGrad)({input(1), yt}).front();
  } else {
    dx = (*dxGrad)({yt, input(1)}).front();
  }

  // Control execution flow
  auto depend = NN::Depend();
  auto de = (*depend)({dxGrad->expr()}).front();

  // dw grad op
  auto dwGrad = new Node();
  dwGrad->CloneOpParam<MatMulParameter>(opParam_);
  dwGrad->set_primitive(schema::PrimitiveType_MatMul);
  auto dwGradParam = reinterpret_cast<MatMulParameter *>(dwGrad->OpParam());
  dwGradParam->a_transpose_ = (!ta || tb);
  dwGradParam->b_transpose_ = ta && tb;
  dwGrad->set_name(name() + "/dwGrad");
  EXPR *dw = nullptr;
  if (tb) {
    dw = (*dxGrad)({yt, input(0), de}).front();
  } else {
    dw = (*dxGrad)({input(0), yt, de}).front();
  }
  std::vector<EXPR *> res = {dx, dw};
  return res;
}

InputM::InputM(const std::vector<int> dims, TypeId data_type, int fmt) : Node() {
    expr()->SetSize(0);
    expr()->SetDims(dims);
    expr()->set_data_type(data_type);
    expr()->set_format(fmt);
    set_primitive(schema::PrimitiveType_NONE);
  }

ReduceM::ReduceM(schema::ReduceMode mode,bool keep_dims, const std::vector<int> &axis) :Node() {
  expr()->SetSize(2);
  ReduceParameter *param = reinterpret_cast<ReduceParameter *>(malloc(sizeof(ReduceParameter)));
  param->mode_ = mode;
  param->keep_dims_ = keep_dims;
  param->reduce_to_end_ = false; // TODO what is it?
  SetOpParam(param);
  set_name(UniqueName("Reduce"));
  set_primitive(schema::PrimitiveType_ReduceFusion);
  Node::CreateConstTensor(1, {static_cast<int32_t>(axis.size())}, kNumberTypeInt32, KHWC, "axis", axis.data());
}

Node *AdamM::Clone() {
  auto a = new AdamM(lr_);
  return a;
}

namespace NN {
Node *Input(const std::vector<int> dims, TypeId data_type, int fmt) {
  auto i = new InputM(dims, data_type, fmt);
  return i;
}

Node *Conv2D(const ConvConfig &cfg) {
  auto c = new ConvM(cfg);
  return c;
}

Node *Relu() {
  auto r = new ActM(schema::ActivationType_RELU);
  r->set_name(r->UniqueName("Relu"));
  return r;
}

Node *Dense(int in, int out, bool has_bias) {
  auto l = new DenseM(in, out, has_bias);
  return l;
}

Node *Add() {
  auto a = new AddM();
  return a;
}

Node *SoftmaxCrossEntropy() {
  auto s = new SoftmaxCrossEntropyM();
  return s;
}

Node *Adam(float lr) {
  auto a = new AdamM(lr);
  return a;
}

Net *Sequential() {
  auto s = new mindspore::lite::Sequential();
  return s;
}

Node *Depend() {
  auto d = new DependM();
  return d;
}

Node *Softmax() {
  auto node = new Node(Node::UniqueName("SoftMax"));
  node->set_primitive(schema::PrimitiveType_Softmax);
  return node;
}
Node *BatchNorm2D(int outp, float momentum, float epsilon) {
  auto node = new BatchNorm2dM(outp, momentum, epsilon);
  return node;
}

Node *Sigmoid() {
  auto s = new ActM(schema::ActivationType_SIGMOID);
  s->set_name(Node::UniqueName("Sigmoid"));
  return s;
}
Node *DropOut() {
  auto node = new Node(Node::UniqueName("DropOut"));
  node->set_primitive(schema::PrimitiveType_Dropout);
  return node;
}
Node *ReLU6() {
  auto r = new ActM(schema::ActivationType_RELU6);
  r->set_name(Node::UniqueName("ReLU6"));
  return r;
}
Node *ReduceMean(bool keep_dims, const std::vector<int> &axis) {
  auto node = new ReduceM(schema::ReduceMode_ReduceMean, keep_dims, axis);
  node->set_name(Node::UniqueName("ReduceMean"));
  return node;
}

Node *ReduceSum(bool keep_dims, const std::vector<int> &axis) {
  auto node = new ReduceM(schema::ReduceMode_ReduceSum, keep_dims, axis);
  node->set_name(Node::UniqueName("ReduceSum"));
  return node;
}

Node *Reshape(const std::vector<int> &shape) {
  auto node = new ReshapeM(shape);
  node->set_name(Node::UniqueName("Reshape"));
  return node;
}

};  // namespace NN

}  // namespace lite
}  // namespace mindspore