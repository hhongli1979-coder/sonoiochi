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

enum OPS {
  OP_INPUT,
  OP_CONV,
  OP_ACT,
  OP_DENSE,
  OP_ADD,
  OP_SOFTMAXCE,
  OP_MAXPOOL,
  OP_TRANSPOSE,
  OP_BIASADD,
  OP_RESHAPE
};

class Node {
 public:
  Node(const std::string name) : name_(name) {}
  virtual ~Node();
  Node(){};
  EXPR *create(std::string name) {
    auto v = new EXPR;
    v->set_node(this);
    name_ = name;
    return v;
  }
  virtual std::vector<EXPR *> operator()(const std::vector<EXPR *> &inputs) {
    auto x = construct(inputs);
    return x;
  }

  void set_primitive(int primitive) { primitive_ = primitive; }
  int primitive() { return primitive_; }
  virtual std::vector<EXPR *> construct(const std::vector<EXPR *> &inputs);
  std::vector<EXPR *> construct(const std::initializer_list<EXPR *> &inputs);
  std::string name() { return name_; }
  void set_name(std::string name) { name_ = name; }
  virtual void RenameOps(std::string name){}
  size_t Load(std::string file_name, size_t offset = 0);
  std::vector<Params *> params() { return params_; }
  // Params weight_;
  const OpParameter *OpParam() { return opParam_; }
  void SetOpParam(OpParameter *opParam) { opParam_ = opParam; }
  void SetOpParam(void *opParam) { opParam_ = reinterpret_cast<OpParameter *>(opParam); }
  virtual Params weight() { return *params_.at(0); }
  virtual void LoadTensors(const std::vector<const schema::Tensor *> value_tensors) {}
 protected:
  std::vector<Params *> params_;
  OpParameter *opParam_ = nullptr;

 private:
  std::string name_;
  int primitive_;
  Params param_;
};
}  // namespace lite
}  // namespace mindspore

#endif  // MINDSPORE_LITE_SRC_EXPRESSION_NODE_H_