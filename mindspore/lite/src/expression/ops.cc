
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
#include "src/expression/param.h"
#include "src/expression/cfg.h"
#include "src/expression/sequencial.h"
#include "nnacl/conv_parameter.h"
#include "nnacl/matmul_parameter.h"
#include "src/common/log.h"

namespace mindspore {
namespace lite {

ConvM::ConvM(const ConvConfig &cfg) {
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
  std::vector<int> dims = {conv_param->output_channel_, conv_param->input_channel_, conv_param->kernel_h_,
                           conv_param->kernel_w_};
  auto node =  Node::CreateWeights(1, dims, "weights");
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

EXPR *ConvM::Grad(int index, EXPR *yt) {
  auto node = new Node();
  node->SetOpParam(opParam_);
  switch (index) {
    case 0:
      node->set_primitive(schema::PrimitiveType_Conv2DBackpropInputFusion);
      node->set_name(name() + "/inputGrad");
      node->expr()->set_params({yt, input(1)});
      break;
    case 1:
      node->set_primitive(schema::PrimitiveType_Conv2DBackpropFilterFusion);
      node->set_name(name() + "/filterGrad");
      node->expr()->set_params({yt, input(0)});
      break;
  }
  return node->expr();
}

DenseM::DenseM(int in, int out, bool has_bias) : in_(in), out_(out) {
  auto op_param = malloc(sizeof(MatMulParameter));
  if (op_param == nullptr) {
    MS_LOG(ERROR) << " cannot allocate MatMulParameter";
    return;
  }
  SetOpParam(op_param);
  auto param = reinterpret_cast<MatMulParameter *>(opParam_.get());
  param->row_ = in;
  param->col_ = out;
  Init();
  auto weights_data = input(1)->node()->data();
  Param::Mode mode = Param::UNIFORM;
  weights_data->Fill(mode);
}
void DenseM::CreateWeights() {
  auto param = reinterpret_cast<MatMulParameter *>(opParam_.get());
  std::vector<int> dims = {param->row_, param->col_};
  auto node = Node::CreateWeights(1, dims, "weights");
  AddLearn(node);
}

EXPR *DenseM::Grad(int index, EXPR *yt) {
  auto node = new Node();
  node->CloneOpParam<MatMulParameter>(opParam_);
  node->set_primitive(schema::PrimitiveType_MatMul);
  auto param = reinterpret_cast<MatMulParameter *>(node->OpParam());
  switch (index) {
    // input grad
    case 0:
      param->a_transpose_ = true;
      node->expr()->set_params({input(1), yt});
      node->set_name(name() + "/inputGrad");
      break;
    case 1:
      param->b_transpose_ = true;
      node->set_name(name() + "/filterGrad");
      node->expr()->set_params({yt, input(0)});
      break;
  }
  return node->expr();
}

Node *AdamM::Clone() {
  auto a= new AdamM(lr_);
  return a;
}


namespace NN {
Node *Input(const std::vector<int> dims) {
  auto i = new InputM(dims);
  return i;
}

Node *Conv(const ConvConfig &cfg) {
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

Node *Sequencial() {
  auto s = new mindspore::lite::Sequencial();
  return s;
}

};  // namespace NN

}  // namespace lite
}  // namespace mindspore