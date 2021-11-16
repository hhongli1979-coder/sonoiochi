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

#include "src/expression/import.h"
#include "ops/populate/populate_register.h"
#include "src/expression/cfg.h"
#include "src/expression/node.h"
#include "src/expression/ops.h"

namespace mindspore {
namespace lite {

OpParameter *Import::GetAttr(const schema::Primitive *prim) {
  auto parameter_gen = PopulateRegistry::GetInstance()->GetParameterCreator(prim->value_type(), SCHEMA_CUR);
  if (parameter_gen == nullptr) {
    MS_LOG(ERROR) << "PopulateParameter return nullptr, type: " << schema::EnumNamePrimitiveType(prim->value_type());
    return nullptr;
  }
  auto parameter = parameter_gen(prim);
  if (parameter == nullptr) {
    MS_LOG(ERROR) << "parameter is nullptr.";
    return nullptr;
  }
  return parameter;
}

Node *Import::CreateNode(const schema::CNode *cnode) {
  Node *node;
  auto param = GetAttr(cnode->primitive());
  switch (cnode->primitive()->value_type()) {
    case mindspore::schema::PrimitiveType_Conv2DFusion: {
      auto conv_node = new ConvM();
      conv_node->SetOpParam(param);
      node = conv_node;
    } break;
    case mindspore::schema::PrimitiveType_Activation:
      break;
    case mindspore::schema::PrimitiveType_MatMul:
      break;
    case mindspore::schema::PrimitiveType_MaxPoolFusion:
      break;
    case mindspore::schema::PrimitiveType_Transpose:
      break;
    case mindspore::schema::PrimitiveType_BiasAdd:
      break;
    default:
      break;
  }
  return node;
}

Node *Import::ImportMs(const schema::MetaGraph *metaGraph) {
  Node *node;
  for (size_t i = 0; i < metaGraph->nodes()->size(); i++) {
    std::unordered_map<int, int> outputs;
    auto Cnode = metaGraph->nodes()->Get(i);
    // create expression from node //
    node = CreateNode(Cnode);
  }
  return node;
}

}  // namespace lite
}  // namespace mindspore
