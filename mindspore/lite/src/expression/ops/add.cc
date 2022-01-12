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

#include "src/expression/ops/add.h"
#include <memory>
#include "src/expression/ops_utils.h"
#include "src/expression/ops.h"
#include "src/expression/import.h"
#include "nnacl/arithmetic.h"

namespace mindspore {
namespace lite {

AddM::AddM() {
  auto op_param = malloc(sizeof(ArithmeticParameter));
  if (op_param == nullptr) {
    MS_LOG(ERROR) << " cannot allocate ActivationParameter";
    return;
  }
  SetOpParam(op_param);
  expr()->SetSize(2);
  set_primitive(schema::PrimitiveType_AddFusion);
  set_name(UniqueName("Add"));
}

std::vector<EXPR *> AddM::Grad(EXPR *yt) {
  // auto input_num = InputsNum();
  // MS_ASSERT(input_num != 2);

  auto shpae_of_x = input(0)->dims();
  auto shpae_of_y = input(1)->dims();
  auto reduce_dx = yt;
  auto reduce_dy = yt;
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

std::unique_ptr<schema::CNodeT> AddM::CreateCNode(std::vector<uint32_t> inputIndex, std::vector<uint32_t> outputIndex) {
  auto add_node = Node::CreateCNode(inputIndex, outputIndex);
  auto prim = new schema::AddFusionT;
  prim->activation_type = schema::ActivationType_NO_ACTIVATION;
  add_node->primitive->value.value = prim;
  return add_node;
}

static ImportReg reg(schema::PrimitiveType_AddFusion,ReturnNode<AddM>);
namespace NN {
Node *Add() {
  auto a = new AddM();
  return a;
}
}  // namespace NN

}  // namespace lite
}  // namespace mindspore
