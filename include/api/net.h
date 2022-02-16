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
#include <unordered_set>
#include "include/api/types.h"
#include "include/api/data_type.h"
#include "include/api/cfg.h"

namespace mindspore {

#define REG(_name) Register(_name, #_name)

class Expr;
class Node_Impl;
class Net_Impl;
class NodeSet;
class Net;

class NetBase {
   public:
   NetBase()=default;
   virtual std::vector<Expr *> operator()(const std::vector<Expr *> &inputs)=0;
   virtual void Add(NetBase *element) = 0;
};

class Node : public NetBase {
  public:
  Node();
  Expr *Create(std::string name);
  std::vector<Expr *> operator()(const std::vector<Expr *> &inputs) override;
  void Add(NetBase *element) override;
  private:
  friend Node_Impl;
  friend Net_Impl;
  friend Net;
  std::shared_ptr<Node_Impl> impl_ = nullptr;
};

class Net : public NetBase {
   public:
   Net();
   Net(std::string name);
   virtual std::vector<Expr *> construct(const std::vector<Expr *> &inputs);
   std::vector<Expr *> add(const std::vector<Expr *> &inputs);
   std::vector<Expr *> operator()(const std::vector<Expr *> &inputs);
   void Register(Net *net, std::string &&name);
   void Register(Node *node, std::string &&name);
   std::shared_ptr<NodeSet> trainable_params();
   int MakeMs(std::string file_name);
   Net *TrainNet(Node *optimizer, Node *loss_fn , std::vector<Expr *> inputs);
   void Add(NetBase *element) override;
  private:
  friend Net_Impl;
  std::shared_ptr<Net_Impl> impl_;
};

namespace NN {
Net  *Sequential();
Node *Adam(std::shared_ptr<NodeSet> learn, const AdamConfig &cfg);
Node *Add();
Node *BatchNorm2D(int outp, float momentum = 0.1, float epsilon = 1e-5f);
Node *Conv2D(const ConvConfig &cfg);
Node *Dense(const DenseConfig &cfg);
Node *DropOut(float keep_ratio = 0.5);
Node *Input(std::vector<int> dims, DataType data_type = DataType::kNumberTypeFloat32, int fmt = NHWC);
Node *ReduceMean(bool keep_dims, const std::vector<int> &dims);
Node *Relu();
Node *ReLU6();
Node *Sigmoid();
Node *Softmax(int axis = -1);
Node *SoftmaxCrossEntropy();

};  // namespace NN

}  // namespace mindspore

#endif  // MINDSPORE_INCLUDE_API_NODE_H_