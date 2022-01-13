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

#include "src/expression/ops/reduce.h"
#include "src/expression/ops.h"
#include "src/expression/import.h"
#include "nnacl/reduce_parameter.h"

namespace mindspore {
namespace lite {

ReduceM::ReduceM(schema::ReduceMode mode,bool keep_dims, const std::vector<int> &axis) :Node() {
  expr()->SetSize(2);
  ReduceParameter *param = reinterpret_cast<ReduceParameter *>(malloc(sizeof(ReduceParameter)));
  param->mode_ = mode;
  param->keep_dims_ = keep_dims;
  param->reduce_to_end_ = false; // TODO what is it?
  SetOpParam(param);
  set_name(UniqueName("Reduce"));
  set_primitive(schema::PrimitiveType_ReduceFusion);
  Node::CreateConstTensor(1, {static_cast<int32_t>(axis.size())}, kNumberTypeInt32, KHWC, "axis", axis.data());
}
std::unique_ptr<mindspore::schema::CNodeT> ReduceM::CreateCNode(std::vector<uint32_t> inputIndex,
                                                        std::vector<uint32_t> outputIndex) {

auto reduce_param = reinterpret_cast<const ReduceParameter *>(OpParam());
auto reduce_node = Node::CreateCNode(inputIndex,outputIndex);
auto prim = new schema::ReduceFusionT;
prim->keep_dims= reduce_param->keep_dims_;
prim->mode = static_cast<schema::ReduceMode>(reduce_param->mode_);
prim->coeff = reduce_param->coeff;
prim->reduce_to_end = reduce_param->reduce_to_end_;
reduce_node->primitive->value.value = prim;
return reduce_node;
}

static ImportReg reg(schema::PrimitiveType_ReduceFusion,ReturnNode<ReduceM>);


namespace NN {
Node *ReduceSum(bool keep_dims, const std::vector<int> &axis) {
  auto node = new ReduceM(schema::ReduceMode_ReduceSum, keep_dims, axis);
  node->set_name(Node::UniqueName("ReduceSum"));
  return node;
}
Node *ReduceMean(bool keep_dims, const std::vector<int> &axis) {
  auto node = new ReduceM(schema::ReduceMode_ReduceMean, keep_dims, axis);
  node->set_name(Node::UniqueName("ReduceMean"));
  return node;
}
}

}
}
