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

#ifndef MINDSPORE_LITE_SRC_EXPRESSION_OPS_H_
#define MINDSPORE_LITE_SRC_EXPRESSION_OPS_H_

#include "src/expression/node.h"
#include "src/expression/cfg.h"
#include "inner/model_generated.h"

namespace mindspore {
namespace lite {
class InputM : public Node {
 public:
  InputM(const std::vector<int> dims) : dims_(dims) { set_primitive(OP_INPUT); }
  std::vector<int> dims() { return dims_; }

 private:
  std::vector<int> dims_;
};

class ConvM : public Node {
 public:
  ConvM() { Init(); }
  explicit ConvM(const ConvConfig &cfg);
  Params weight() { return weight_; }
  std::string weight_init() { return weight_init_; }
  void LoadTensors(const std::vector<const schema::Tensor *> value_tensors) override;
 private:
  void Init() {
    set_primitive(OP_CONV);
    params_ = {&weight_};
  }
  std::string weight_init_;
  Params weight_;
};

class ActM : public Node {
 public:
  ActM() { Init(); }
  ActM(schema::ActivationType type) : type_(type) { Init(); }
  schema::ActivationType type_;

 private:
  void Init() { set_primitive(OP_ACT); }
};
class DenseM : public Node {
 public:
  DenseM() { Init(); }
  DenseM(int in, int out, bool has_bias) : in_(in), out_(out) { Init(); }
  Params weight() override { return weight_; }

 private:
  void Init() {
    set_primitive(OP_DENSE);
    params_.push_back(&weight_);
  }
  Params weight_;
  int in_;
  int out_;
};

class SoftmaxCrossEntropyM : public Node {
 public:
  SoftmaxCrossEntropyM() { set_primitive(OP_SOFTMAXCE); }
};

class MaxPoolM : public Node {
 public:
  MaxPoolM() { set_primitive(OP_MAXPOOL); }
};

class TransposeM : public Node {
 public:
  TransposeM() { set_primitive(OP_TRANSPOSE); }
};

class BiasAddM : public Node {
 public:
  BiasAddM() { set_primitive(OP_BIASADD); }
};

class ReshapeM : public Node {
 public:
  ReshapeM() { set_primitive(OP_RESHAPE); }
  Params shape;
};

namespace NN {
Node *Conv(const ConvConfig &cfg);
Node *Relu();
Node *Dense(int in, int out, bool has_bias = false);
Node *Input(const std::vector<int> dims);
Node *Add();
Node *SoftmaxCrossEntropy();
Node *Adam(std::vector<Params *> params, float lr);
};  // namespace NN

}  // namespace lite
}  // namespace mindspore
#endif  // MINDSPORE_LITE_SRC_EXPRESSION_OPS_H_
