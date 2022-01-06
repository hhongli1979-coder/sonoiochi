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

#include "src/expression/exports/exportAdd.h"
#include "nnacl/matmul_parameter.h"
namespace mindspore {
namespace lite {

std::unique_ptr<mindspore::schema::CNodeT> ExportAdd::CreateNode(Node *node, std::vector<uint32_t> inputIndex,
                                                        std::vector<uint32_t> outputIndex) {

  auto add_node = Export::CreateNode(node,inputIndex,outputIndex);
  auto prim = new schema::AddFusionT;
  prim->activation_type = schema::ActivationType_NO_ACTIVATION;
  add_node->primitive->value.value = prim;
  return add_node;
}

static ExportRegister<ExportAdd> reg(schema::PrimitiveType_AddFusion);

}  // namespace lite
}  // namespace mindspore
