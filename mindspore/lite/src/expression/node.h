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

#ifndef MINDSPORE_LITE_SRC_EXPRESSION_NODE_H_
#define MINDSPORE_LITE_SRC_EXPRESSION_NODE_H_

#include <vector>
#include <string>
#include <iostream>
#include <memory>
#include "inner/model_generated.h"
#include "src/expression/params.h"
#include "src/expression/expr.h"
#include "nnacl/op_base.h"



namespace mindspore {
namespace lite {

enum OPS { OP_INPUT, OP_BLOCK, OP_CONV, OP_ACT, OP_DENSE, OP_ADD, OP_SOFTMAXCE };

#define REG(_name)                                                              \
  _name->set_name(this->name().empty() ? #_name : this->name() + "/" + #_name); \
  ops_.push_back(_name);                                                        \
  _name->RenameOps(_name->name());

class Node {
 public:
  Node(std::string name);
  Node(){};
  EXPR *create(std::string name) {
    auto v = new EXPR;
    v->node_ = this;
    name_ = name;
    return v;
  }
  std::vector<EXPR*> operator()(const std::vector<EXPR *> &inputs) {
     auto x = construct(inputs);
     output_ = x;
     return x;
  }
  void RenameOps(std::string name);
  void set_primitive(int primitive) { primitive_ = primitive; }
  int primitive() { return primitive_; }
  virtual std::vector<EXPR *> construct(const std::vector<EXPR *> &inputs);
  std::vector<EXPR*> construct(const std::initializer_list<EXPR *> &inputs);
  std::string name() { return name_; }
  void set_name(std::string name) { name_ = name; }
  std::vector<Node *> ops_;
  Node *add_;
  size_t Load(std::string file_name, size_t offset = 0);
  void PrintDot() {EXPR::PrintDot(output_);}
  std::unique_ptr<Node> TrainNet(Node *optimizer, Node *loss_fn, std::vector<EXPR*> inputs) { return nullptr;}
  std::vector<Params *> params() {return params_;}
  // Params weight_;
  virtual Params weight() {return *params_.at(0);}
  virtual Params bias() {return *params_.at(1);}
  mindspore::schema::MetaGraphT *MakeMs();
  const OpParameter *OpParam() {return opParam_;}
  void SetOpParam(OpParameter *opParam) {opParam_= opParam;}
 protected:
  std::vector<Params *> params_;
  OpParameter *opParam_;

 private:
  std::string name_;
  int primitive_;
  Params param_;
  
  std::vector<EXPR *> output_;
};
}  // namespace expression
}  // namespace mindspore

#endif  // MINDSPORE_LITE_SRC_EXPRESSION_NODE_H_