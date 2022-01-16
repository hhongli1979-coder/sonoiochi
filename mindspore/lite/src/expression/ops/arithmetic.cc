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

#include "src/expression/ops/arithmetic.h"
#include <memory>
#include "src/expression/ops_utils.h"
#include "src/expression/ops.h"
#include "nnacl/arithmetic.h"
#include "src/expression/import.h"

namespace mindspore {
namespace lite {

// Common Arithmetic Functionality
ArithmeticM::ArithmeticM(schema::PrimitiveType type) : Node() {
  auto op_param = malloc(sizeof(ArithmeticParameter));
  if (op_param == nullptr) {
    MS_LOG(ERROR) << " cannot allocate ActivationParameter";
    return;
  }
  SetOpParam(op_param);
  expr()->SetSize(2);
  set_primitive(type);
}

std::vector<EXPR *> ArithmeticM::binop_grad_common(EXPR *x, EXPR *y, EXPR *dx, EXPR *dy) {
  auto shpae_of_x = x->dims();
  auto shpae_of_y = y->dims();
  auto reduce_dx = dx;
  auto reduce_dy = dy;
  auto rx = (BroadcastGradientArgs(shpae_of_x, shpae_of_y))();
  if (rx[0].size()) {
    auto reduce_sum = NN::ReduceSum(false, rx[0]);
    reduce_dx = (*reduce_sum)({reduce_dx}).front();
    auto reshape = NN::Reshape(shpae_of_x);
    reduce_dx = (*reshape)({reduce_dx}).front();
  }
  if (rx[1].size()) {
    auto reduce_sum = NN::ReduceSum(false, rx[1]);
    reduce_dy = (*reduce_sum)({reduce_dy}).front();
    auto reshape = NN::Reshape(shpae_of_y);
    reduce_dy = (*reshape)({reduce_dy}).front();
  }
  std::vector<EXPR *> out = {reduce_dx, reduce_dy};
  return out;
}


// Add Op
AddM::AddM() : ArithmeticM(schema::PrimitiveType_AddFusion) {
  set_name(UniqueName("Add"));
}

std::vector<EXPR *> AddM::Grad(EXPR *yt) {
  return binop_grad_common(input(0), input(1), yt, yt);
}

std::unique_ptr<schema::CNodeT> AddM::CreateCNode(std::vector<uint32_t> inputIndex, std::vector<uint32_t> outputIndex) {
  auto add_node = Node::CreateCNode(inputIndex, outputIndex);
  auto prim = new schema::AddFusionT;
  prim->activation_type = schema::ActivationType_NO_ACTIVATION;
  add_node->primitive->value.value = prim;
  return add_node;
}

static ImportReg AddReg(schema::PrimitiveType_AddFusion, ReturnNode<AddM>);

// Div op
DivM::DivM() : ArithmeticM(schema::PrimitiveType_RealDiv) {
  set_name(UniqueName("RealDiv"));
}
std::vector<EXPR *> DivM::Grad(EXPR *yt) {
  auto x = input(0);
  auto y = input(1);
  auto o = output(0);
  auto div_op = NN::Div();
  auto neg_op = NN::Neg();
  auto mul_op = NN::Mul();
  
  auto bc_x = (*div_op)({yt, y}).front();
  auto bc_y = (*neg_op)((*mul_op)({bc_x, o})).front();
  return binop_grad_common(x, y, bc_x, bc_y);
}

std::unique_ptr<schema::CNodeT> DivM::CreateCNode(std::vector<uint32_t> inputIndex, std::vector<uint32_t> outputIndex) {
  auto add_node = Node::CreateCNode(inputIndex, outputIndex);
  auto prim = new schema::RealDivT;
  add_node->primitive->value.value = prim;
  return add_node;
}
static ImportReg DivReg(schema::PrimitiveType_DivFusion, ReturnNode<DivM>);

// Mul op
MulM::MulM() : ArithmeticM(schema::PrimitiveType_MulFusion) {
  set_name(UniqueName("Mul"));
}

std::vector<EXPR *> MulM::Grad(EXPR *yt) {
  auto mul_dx = NN::Mul();
  auto mul_dy = NN::Mul();
  auto x = input(0);
  auto y = input(1);

  auto bc_dx = (*mul_dx)({y, yt}).front();
  auto bc_dy = (*mul_dy)({x, yt}).front();
  return binop_grad_common(x, y, bc_dx, bc_dy);
}

std::unique_ptr<schema::CNodeT> MulM::CreateCNode(std::vector<uint32_t> inputIndex, std::vector<uint32_t> outputIndex) {
  auto mul_node = Node::CreateCNode(inputIndex, outputIndex);
  auto prim = new schema::MulFusionT;
  prim->activation_type = schema::ActivationType_NO_ACTIVATION;
  mul_node->primitive->value.value = prim;
  return mul_node;
}
static ImportReg MulReg(schema::PrimitiveType_MulFusion, ReturnNode<MulM>);

// Sub op
SubM::SubM() : ArithmeticM(schema::PrimitiveType_SubFusion) {
  set_name(UniqueName("Sub"));
}

std::vector<EXPR *> SubM::Grad(EXPR *yt) {
  auto x = input(0);
  auto y = input(1);
  auto neg = NN::Neg();
  auto neg_grad = (*neg)({yt}).front();
  return binop_grad_common(x, y, yt, neg_grad);
}

std::unique_ptr<schema::CNodeT> SubM::CreateCNode(std::vector<uint32_t> inputIndex, std::vector<uint32_t> outputIndex) {
  auto sub_node = Node::CreateCNode(inputIndex, outputIndex);
  auto prim = new schema::SubFusionT;
  prim->activation_type = schema::ActivationType_NO_ACTIVATION;
  sub_node->primitive->value.value = prim;
  return sub_node;
}
static ImportReg SubReg(schema::PrimitiveType_SubFusion, ReturnNode<SubM>);

namespace NN {
Node *Add() {
  auto a = new AddM();
  return a;
}
Node *Sub() {
  auto a = new SubM();
  return a;
}
Node *Mul() {
  auto a = new MulM();
  return a;
}
Node *Div() {
  auto a = new DivM();
  return a;
}

}  // namespace NN

}  // namespace lite
}  // namespace mindspore
