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
#include "src/expression/ops/activation.h"
#include "nnacl/fp32/activation_fp32.h"
#include "src/expression/import.h"
#include "src/expression/ops.h"
#include "include/api/net.h"
#include "src/cxx_api/expression/node_impl.h"

namespace mindspore {

Node *Node_Impl::Relu() {
  auto pnode = new (std::nothrow) Node();
  if (pnode == nullptr) {
    MS_LOG(ERROR) << "Cannot allocate node";
    return nullptr;
  }
  pnode->impl_.reset(this);
  pnode_ = pnode;
  auto node = lite::NN::Relu();
  if (node == nullptr) {
    MS_LOG(ERROR) << "Cannot allocate operation";
    return nullptr;
  }
  node_ = node;
  return pnode;
}

Node *Node_Impl::ReLU6() {
  auto pnode = new (std::nothrow) Node();
  if (pnode == nullptr) {
    MS_LOG(ERROR) << "Cannot allocate node";
    return nullptr;
  }
  pnode->impl_.reset(this);
  pnode_ = pnode;
  auto node = lite::NN::ReLU6();
  if (node == nullptr) {
    MS_LOG(ERROR) << "Cannot allocate operation";
    return nullptr;
  }
  node_ = node;
  return pnode;
}

Node *Node_Impl::Sigmoid() {
  auto pnode = new (std::nothrow) Node();
  if (pnode == nullptr) {
    MS_LOG(ERROR) << "Cannot allocate node";
    return nullptr;
  }
  pnode->impl_.reset(this);
  pnode_ = pnode;
  auto node = lite::NN::Sigmoid();
  if (node == nullptr) {
    MS_LOG(ERROR) << "Cannot allocate operation";
    return nullptr;
  }
  node_ = node;
  return pnode;
}


namespace NN {
Node *Relu() {
  Node_Impl impl;
  return impl.Relu();
}
Node *ReLU6() {
  Node_Impl impl;
  return impl.ReLU6();
}

Node *Sigmoid() {
  Node_Impl impl;
  return impl.Sigmoid();
}


}  // namespace NN

namespace lite {

ActM::ActM(schema::ActivationType type) : Node() {
  auto op_param = malloc(sizeof(ActivationParameter));
  if (op_param == nullptr) {
    MS_LOG(ERROR) << " cannot allocate ActivationParameter";
    return;
  }
  SetOpParam(op_param);
  set_primitive(schema::PrimitiveType_Activation);
  ActivationParameter *act_param = reinterpret_cast<ActivationParameter *>(opParam_.get());
  act_param->type_ = type;
  act_param->alpha_ = 0.f;
  act_param->min_val_ = 0.f;
  act_param->max_val_ = 0.f;
}

std::vector<EXPR *> ActM::Grad(EXPR *yt) {
  auto actGrad = new ActGradM(*this);
  PushOp(actGrad);
  auto param = reinterpret_cast<ActivationParameter *>(actGrad->OpParam());
  EXPR *ag = nullptr;
  actGrad->expr()->SetSize(2);
  if ((param->type_ == schema::ActivationType_SIGMOID) || (param->type_ == schema::ActivationType_TANH)) {
    ag = (*actGrad)({output(0), yt}).front();
  } else if ((param->type_ == schema::ActivationType_HSWISH) || (param->type_ == schema::ActivationType_HSIGMOID) ||
             (param->type_ == schema::ActivationType_RELU6)) {
    ag = (*actGrad)({yt, input(0)}).front();
  } else if (param->type_ == schema::ActivationType_GELU) {
    actGrad->expr()->SetSize(3);
    ag = (*actGrad)({yt, input(0), output(0)}).front();
  } else {
    ag = (*actGrad)({yt, output(0)}).front();
  }
  std::vector<EXPR *> res = {ag};
  return res;
}

int ActM::UnPopulate(const std::unique_ptr<schema::CNodeT> &cnode) {
  auto act_param = reinterpret_cast<const ActivationParameter *>(OpParam());
  auto prim = new schema::ActivationT;
  prim->activation_type = static_cast<decltype(prim->activation_type)>(act_param->type_);
  prim->alpha = act_param->alpha_;
  prim->min_val = act_param->min_val_;
  prim->max_val = act_param->max_val_;
  cnode->primitive->value.value = prim;
  return RET_OK;
}

static ImportReg reg(schema::PrimitiveType_Activation, ReturnNode<ActM>);

ActGradM::ActGradM(Node &node) {
  CloneOpParam<ActivationParameter>(node.OpParam());
  set_primitive(schema::PrimitiveType_ActivationGrad);
  set_name(node.name() + kGradName + "/actGrad");
}

std::vector<EXPR *> ActGradM::Grad(EXPR *yt) { return {}; }

int ActGradM::UnPopulate(const std::unique_ptr<schema::CNodeT> &cnode) {
  auto act_param = reinterpret_cast<const ActivationParameter *>(OpParam());
  auto prim = new schema::ActivationGradT;
  prim->activation_type = static_cast<decltype(prim->activation_type)>(act_param->type_);
  prim->alpha = act_param->alpha_;
  cnode->primitive->value.value = prim;
  return RET_OK;
}

static ImportReg regGrad(schema::PrimitiveType_ActivationGrad, ReturnNode<ActGradM>);
namespace NN {
Node *ReLU6() {
  auto r = new ActM(schema::ActivationType_RELU6);
  r->set_name(Node::UniqueName("ReLU6"));
  return r;
}
Node *Sigmoid() {
  auto s = new ActM(schema::ActivationType_SIGMOID);
  s->set_name(Node::UniqueName("Sigmoid"));
  return s;
}
Node *Relu() {
  auto r = new ActM(schema::ActivationType_RELU);
  r->set_name(r->UniqueName("Relu"));
  return r;
}
}  // namespace NN
}  // namespace lite
}  // namespace mindspore
