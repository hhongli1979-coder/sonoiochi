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

#include "src/expression/exports/exportAct.h"
#include <memory>
#include "src/expression/ops.h"
#include "nnacl/fp32/activation_fp32.h"
namespace mindspore {
namespace lite {

std::unique_ptr<mindspore::schema::CNodeT> ExportAct::CreateNode(Node *node, std::vector<uint32_t> inputIndex,
                                                                 std::vector<uint32_t> outputIndex) {

  auto act_param = reinterpret_cast<const  ActivationParameter *>(node->OpParam());
  auto cnode = Export::CreateNode(node,inputIndex,outputIndex);
  auto prim = new schema::ActivationT;
  prim->activation_type = static_cast<decltype(prim->activation_type)>(act_param->type_);
  prim->alpha = act_param->alpha_;
  prim->min_val = act_param->min_val_;
  prim->max_val = act_param->max_val_;
  cnode->primitive->value.value = prim;
  return cnode;
}

static ExportRegister<ExportAct> reg(schema::PrimitiveType_Activation);
}  // namespace lite
}  // namespace mindspore
