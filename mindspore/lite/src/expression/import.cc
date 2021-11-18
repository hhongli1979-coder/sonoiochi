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

Node *Import::CreateNode(const schema::CNode *cnode, std::vector<const schema::Tensor *> value_tensors) {
  Node *node;
  auto param = GetAttr(cnode->primitive());
  switch (cnode->primitive()->value_type()) {
    case mindspore::schema::PrimitiveType_Conv2DFusion: {
      auto conv_node = new ConvM();
      conv_node->SetOpParam(param);
      auto data = value_tensors.at(0)->data();
      conv_node->weight().Copy(data->data(), data->size());
      node = conv_node;
    } break;
    case mindspore::schema::PrimitiveType_Activation: {
      auto act_node= new ActM();
      act_node->SetOpParam(param);
      node = act_node;
    }
      break;
    case mindspore::schema::PrimitiveType_MatMul: {
      auto dense_node = new DenseM();
      dense_node->SetOpParam(param);
      auto data = value_tensors.at(0)->data();
      dense_node->weight().Copy(data->data(), data->size());
      node = dense_node;
    }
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

Net *Import::ImportMs(const schema::MetaGraph *metaGraph) {
  Net *net = nullptr;
  Node *node;
  std::unordered_map<int, EXPR *> outputs;
  // save inputs
  for (size_t i=0; i < metaGraph->inputIndex()->size(); i++) {
    auto tensor_id = metaGraph->inputIndex()->Get(i);
    const schema::Tensor *tensor = metaGraph->allTensors()->Get(tensor_id);
    std::vector dims(tensor->dims()->data(), tensor->dims()->data()+ tensor->dims()->size());
    Node *input = NN::Input(dims);
    EXPR *e = input->create("input" + std::to_string(i));
    outputs[tensor_id] = e;
  }
  for (size_t i = 0; i < metaGraph->nodes()->size(); i++) {
    auto Cnode = metaGraph->nodes()->Get(i);
    std::vector<const schema::Tensor *> value_tensors;
    std::vector<EXPR *> param_tensors;
    for (size_t j = 0; j < Cnode->inputIndex()->size(); j++) {
      int tensor_id = Cnode->inputIndex()->Get(j);
      const schema::Tensor *tensor = metaGraph->allTensors()->Get(tensor_id);
      if (tensor->nodeType() == NodeType::NodeType_ValueNode) {
        value_tensors.push_back(tensor);
      } else {
        auto iter = outputs.find(tensor_id);
        if (iter == outputs.end()) {
          MS_LOG(ERROR) << "could not find source for tensor " << tensor_id;
          return nullptr;
        } else {
          param_tensors.push_back(iter->second);
        }
      }
    }
    // create expression from node //
    node = CreateNode(Cnode, value_tensors);
    std::vector<EXPR *> e = (*node)(param_tensors);
    for (size_t j = 0; j < Cnode->outputIndex()->size(); j++) {
      int tensor_id = Cnode->outputIndex()->Get(j);
      outputs[tensor_id] = e.at(j);
    }
  }
   std::vector<EXPR *>out;
   for (size_t i=0; i < metaGraph->outputIndex()->size(); i++) {
    auto tensor_id = metaGraph->inputIndex()->Get(i);
    auto iter = outputs.find(tensor_id);
    if (iter == outputs.end()) {
          MS_LOG(ERROR) << "could not find source for tensor " << tensor_id;
          return nullptr;
        } else {
          net->PushOutput(iter->second);
        }
  }
  return net;
}

}  // namespace lite
}  // namespace mindspore
