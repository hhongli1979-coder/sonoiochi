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

namespace mindspore {
namespace lite {
class InputM : public Node {
 public:
  InputM(std::vector<int> dims) : dims_(dims) {}
  std::vector<int> dims() {return dims_;}
 private:
  std::vector<int> dims_;
};

class ConvM : public Node {
 public:
  ConvM(const ConvConfig &cfg);
  int in_channel_;
  int out_channel_;
  std::vector<int64_t> kernel_size_;
  std::vector<int64_t> stride_;
  PadMode pad_mode_;
  std::vector<int64_t> padding_;
  std::vector<int64_t> diletion_;
  int group_;
  std::string weight_init_;
  Params weight() { return weight_; }

 private:
  Params weight_;
};

class ActM : public Node {
 public:
  ActM(schema::ActivationType type) : type_(type){};
  schema::ActivationType type_;
  float alpha_;
};
class DenseM : public Node {
 public:
  DenseM(int in, int out, bool has_bias) : in_(in), out_(out) { params_.push_back(&weight_); };
  Params weight() override { return weight_; }

 private:
  Params weight_;
  int in_;
  int out_;
};

class SoftmaxCrossEntropyM : public Node {
 public:
  SoftmaxCrossEntropyM() {}
};

namespace NN {
Node *Conv(const ConvConfig &cfg);
Node *Relu();
Node *Dense(int in, int out, bool has_bias = false);
Node *Input(std::vector<int> dims);
Node *Add();
Node *SoftmaxCrossEntropy();
Node *Adam(std::vector<Params *> params, float lr);
};  // namespace NN

}  // namespace expression
}  // namespace mindspore
#endif  // MINDSPORE_LITE_SRC_EXPRESSION_OPS_H_
