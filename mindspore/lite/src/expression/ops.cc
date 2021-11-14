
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
#include "src/expression/params.h"
#include "src/expression/cfg.h"

namespace mindspore {
namespace lite {

ConvM::ConvM(const ConvConfig &cfg) {
  in_channel_ = cfg.in_channel_;
  out_channel_ = cfg.out_channel_;
  kernel_size_ = cfg.kernel_size_;
  stride_ = cfg.stride_;
  pad_mode_ = cfg.pad_mode_;
  padding_ = cfg.padding_;
  diletion_ = cfg.diletion_;
  group_ = cfg.group_;
  weight_init_ = cfg.weight_init_;
  params_ = {&weight_};
}
namespace NN {
Node *Input(std::vector<int> dims) {
  auto i = new InputM(dims);
  i->set_primitive(OP_INPUT);
  return i;
}

Node *Conv(const ConvConfig &cfg) {
  auto c = new ConvM(cfg);
  c->set_primitive(OP_CONV);
  // fill weight
  size_t size = c->out_channel_ * c->in_channel_ * c->kernel_size_[0] * c->kernel_size_[1];
  Params::Mode mode = Params::String2Enum(c->weight_init_);
  c->weight().Fill(size, mode);
  return c;
}

Node *Relu(float th) {
  auto r = new ActM(schema::ActivationType_RELU);
  r->set_primitive(OP_ACT);
  return r;
}

Node *Dense(int in, int out, bool has_bias) {
  auto l = new DenseM(in, out, has_bias);
  l->set_primitive(OP_DENSE);
  return l;
}

Node *Add() {
  auto a = new Node();
  a->set_primitive(OP_ADD);
  return a;
}

Node *SoftmaxCrossEntropy() {
  auto s = new SoftmaxCrossEntropyM();
  s->set_primitive(OP_SOFTMAXCE);
  return s;
}
// TODO
Node *Adam(std::vector<Params *> params, float lr) {
  return nullptr;
}

};  // namespace NN

}  // namespace expression
}  // namespace mindspore