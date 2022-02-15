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

#include <algorithm>
#include <set>
#include <memory>
#include "include/api/net.h"
#include "include/api/cfg.h"
#include "include/api/data_type.h"
#include "src/expression/node.h"
#include "src/expression/expr.h"

#ifndef MINDSPORE_LITE_SRC_CXX_API_TRAIN_NODE_IMPL_H_
#define MINDSPORE_LITE_SRC_CXX_API_TRAIN_NODE_IMPL_H_

namespace mindspore {
using lite::EXPR;
class Node;
class NodeSet {
  public:
    std::set<lite::Node *> set_;
};

class Expr : public EXPR {
 public:
  static std::vector<EXPR *> convert(const std::vector<Expr *> &input) {
    std::vector<EXPR *> vec(input.size());
    std::transform(input.begin(), input.end(), vec.begin(), [](Expr *e) { return reinterpret_cast<EXPR *>(e); });
    return vec;
  }
  static std::vector<Expr *> convert(const std::vector<EXPR *> &input) {
    std::vector<Expr *> vec(input.size());
    std::transform(input.begin(), input.end(), vec.begin(), [](EXPR *e) { return reinterpret_cast<Expr *>(e); });
    return vec;
  }
};

class Node_Impl {
 public:
  std::vector<Expr *> operator()(const std::vector<Expr *> &inputs) {
    auto in = Expr::convert(inputs);
    auto out = (*node_)(in);
    return Expr::convert(out);
  }  
  void set_node(lite::Node *node) {
    if (node_ != nullptr) {
      delete node_;
    }
    node_ = node;
  }
  void set_pnode(Node *node) {pnode_ = node;}

  Node *Adam(std::shared_ptr<NodeSet> learn, const AdamConfig &cfg);
  Node *Add();
  Node *BatchNorm2D(int outp, float momentum = 0.1, float epsilon = 1e-5f);
  Node *Conv2D(const ConvConfig &cfg);
  Node *Dense(const DenseConfig &cfg);
  Node *Div();
  Node *DropOut(float keep_ratio = 0.5);
  Node *Flatten();
  Node *Input(std::vector<int> dims, TypeId data_type = kNumberTypeFloat32, int fmt = NHWC);
  Node *Mul();
  Node *MaxPool2D(const PoolingConfig &cfg);
  Node *AvgPool2D(const PoolingConfig &cfg);
  Node *Neg();
  Node *ReduceMean(bool keep_dims, const std::vector<int> &dims);
  Node *ReduceSum(bool keep_dims, const std::vector<int> &dims);
  Node *Relu();
  Node *ReLU6();
  Node *Reshape(const std::vector<int> &shape);
  Node *Sigmoid();
  Node *Softmax(int axis = -1);
  Node *SoftmaxCrossEntropy();
  Node *Sub();
  lite::Node *node() {return node_;}
  static std::shared_ptr<Node_Impl> &GetImpl(Node *node) {return node->impl_;};
 private:
  Node *pnode_;
  lite::Node *node_;
};

}  // namespace mindspore

#endif  // MINDSPORE_LITE_SRC_CXX_API_TRAIN_NODE_IMPL_H_
