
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
#include "nnacl/conv_parameter.h"
#include "src/common/log.h"

namespace mindspore {
namespace lite {

ConvM::ConvM(const ConvConfig &cfg) {
  void *op_param = malloc(sizeof(ConvParameter));
  if (op_param == nullptr) {
    MS_LOG(ERROR) << " cannot allocate ConvParameter";
    return;
  }
  SetOpParam(op_param);
  ConvParameter *conv_param = reinterpret_cast<ConvParameter *>(opParam_);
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
  weight_init_ = cfg.weight_init_;
  Init();
  std::vector<int> dims = {conv_param->output_channel_,conv_param->input_channel_ ,conv_param->kernel_h_, conv_param->kernel_w_};
  auto weights = NN::Input(dims);
  weights->set_name("weights");
  auto weight_data = weights->data();
  Param::Mode mode = Param::String2Enum(weight_init());
  int size = std::accumulate(dims.begin(),dims.end(),1,std::multiplies<int>());
  weight_data->Fill(size,mode);
  expr()->set_params(1,weights->expr());
}

void ConvM::LoadTensors(const std::vector<const schema::Tensor *> value_tensors) {
  auto data = value_tensors.at(0)->data();
  auto weights = input(1)->node()->data();
  weights->Copy(data->data(), data->size());
}

DenseM::DenseM(int in, int out, bool has_bias) : in_(in), out_(out) {
   std::vector<int> dims = {in_,out_};
   expr()->SetSize(2);
   auto weights = NN::Input(dims);
   weights->set_name("weights");
   auto weight_data = weights->data();
   Param::Mode mode = Param::UNIFORM;
   int size = std::accumulate(dims.begin(),dims.end(),1,std::multiplies<int>());
   weight_data->Fill(size,mode);
   expr()->set_params(1,weights->expr());
   Init();
}

#if 0
 void CovM::Grad(const std::vector<EXPR *> &input) {
   // 
   yt = input[0];
   auto weight_grad = Grad::ConvGradWeight(opParam_,weight_);
   auto input_grad = Grad::ConvGradInput(opParam_);
   auto dx = (*input_grad)({yt});
   auto dw = (*weight_grad)({yt[0],input[0]});
   std::vector<EXPR *> res = {dx};
   for (auto &itr:param_) itr->Grad(dx);
 }

void AddM:Grad(const std::vector<EXPR *> & input) {

}
#endif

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
// TODO
Node *Adam(std::vector<Param *> param, float lr) { return nullptr; }

};  // namespace NN

}  // namespace lite
}  // namespace mindspore