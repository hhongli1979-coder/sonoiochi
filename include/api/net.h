/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_INCLUDE_API_NODE_H_
#define MINDSPORE_INCLUDE_API_NODE_H_

#include <memory>
#include <vector>
$include "include/api/data_type.h"

namespace mindspore {

class EXPR {
  private:
  class EXPR_Impl;
  std::unique_ptr<EXPR_Impl> impl_;
}

class Node {
  private:
  class Node_Impl;
  std::unique_ptr<Node_Impl> impl_;
};

class Net {
  virtual std::vector<EXPR *> construct(const std::vector<EXPR *> &inputs);
  private:
  class Net_Impl;
  std::unique_ptr<Net_Impl> impl_;
}

namespace NN {
Node *Conv2D(const ConvConfig &cfg);
Node *Relu();
Node *Dense(int in, int out, bool has_bias = false);
Node *Input(const std::vector<int> dims, TypeId data_type = kNumberTypeFloat32, int fmt = NHWC);
Node *Add();
Node *Sub();
Node *Div();
Node *Mul();
Node *Neg();
Node *SoftmaxCrossEntropy();
Net *Sequential();
Node *Adam(std::set<Node *> &&learn, const AdamConfig &cfg);

Node *Softmax();
Node *BatchNorm2D(int outp, float momentum = 0.1, float epsilon = 1e-5f);
Node *Sigmoid();
Node *DropOut(float keep_ratio=0.5);
Node *ReLU6();
Node *Reshape(const std::vector<int> &shape);
Node *ReduceMean(bool keep_dims, const std::vector<int> &dims);
Node *ReduceSum(bool keep_dims, const std::vector<int> &dims);
Node *Tile(const std::vector<int> &multiples);

};  // namespace NN

}  // namespace mindspore

#endif  // MINDSPORE_INCLUDE_API_NODE_H_