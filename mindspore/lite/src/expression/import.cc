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
#include "src/expression/ops.h"
#include "src/expression/ops/activation.h"
#include "src/expression/ops/batchnorm.h"
#include "src/expression/ops/biasadd.h"
#include "src/expression/ops/conv.h"
#include "src/expression/ops/dense.h"
#include "src/expression/ops/maxpool.h"
#include "src/expression/ops/reshape.h"
#include "src/expression/ops/transpose.h"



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
  Node *node = nullptr;
  auto param = GetAttr(cnode->primitive());
  switch (cnode->primitive()->value_type()) {
    case mindspore::schema::PrimitiveType_Conv2DFusion: {
      auto conv_node = new ConvM(param);
      conv_node->LoadTensors(value_tensors);
      node = conv_node;
    } break;
    case mindspore::schema::PrimitiveType_Activation: {
      auto opNode = new ActM();
      opNode->SetOpParam(param);
      node = opNode;
    } break;
    case mindspore::schema::PrimitiveType_MatMul: {
      auto OpNode = new DenseM(param);
      auto tensor = value_tensors.at(0);
      auto data = tensor->data();
      auto weights = OpNode->input(1)->node();
      weights->set_name(tensor->name()->str());
      weights->data()->Copy(data->data(), data->size());
      node = OpNode;
    } break;
    case mindspore::schema::PrimitiveType_MaxPoolFusion: {
      auto OpNode = new MaxPoolM();
      OpNode->SetOpParam(param);
      node = OpNode;
    } break;
    case mindspore::schema::PrimitiveType_Transpose: {
      auto OpNode = new TransposeM();
      OpNode->SetOpParam(param);
      node = OpNode;
    } break;
    case mindspore::schema::PrimitiveType_BiasAdd: {
      auto OpNode = new BiasAddM();
      OpNode->SetOpParam(param);
      node = OpNode;
    } break;
    case mindspore::schema::PrimitiveType_Reshape: {
      auto OpNode = new ReshapeM(param);
      OpNode->SetOpParam(param);
      node = OpNode;
    } break;
    default:
      MS_LOG(ERROR) << "primitive " << EnumNamePrimitiveType(cnode->primitive()->value_type()) << " not supported";
      break;
  }
  node->set_name(cnode->name()->str());
  return node;
}

Net *Import::ImportMs(std::string file_name) {
  std::ifstream infile;
  infile.open(file_name, std::ios::binary | std::ios::in);
  if (!infile.good()) {
    MS_LOG(ERROR) << "cannot read " << file_name << std::endl;
    return nullptr;
    ;
  }
  infile.seekg(0, std::ios::end);
  int length = infile.tellg();
  infile.seekg(0, std::ios::beg);
  auto data_ptr = std::make_unique<char[]>(length);
  char *data = data_ptr.get();
  infile.read(data, length);
  infile.close();
  flatbuffers::Verifier verifier = flatbuffers::Verifier(reinterpret_cast<const uint8_t *>(data), length);
  bool res = schema::VerifyMetaGraphBuffer(verifier);
  if (res != true) {
    MS_LOG(ERROR) << "fault file: " << file_name << "(" << length << ")\n";
    return nullptr;
  } else {
    MS_LOG(INFO) << "verify pass file: " << file_name << "(" << length << ")\n";
  }
  buffer_ = data_ptr.get();
  auto metaGraph = schema::GetMetaGraph(data_ptr.release());
  return ImportMs(metaGraph);
}

Net *Import::ImportMs(const schema::MetaGraph *metaGraph) {
  if (metaGraph == nullptr) {
    MS_LOG(ERROR) << "null input";
    return nullptr;
  }
  std::string NetName = "Network";
  if (metaGraph->name() != nullptr) NetName = metaGraph->name()->str();
  auto net = std::make_unique<Net>(NetName);
  Node *node;
  std::unordered_map<int, EXPR *> outputs;
  // save inputs
  for (size_t i = 0; i < metaGraph->inputIndex()->size(); i++) {
    auto tensor_id = metaGraph->inputIndex()->Get(i);
    const schema::Tensor *tensor = metaGraph->allTensors()->Get(tensor_id);
    std::vector dims(tensor->dims()->data(), tensor->dims()->data() + tensor->dims()->size());
    Node *input = NN::Input(dims);
    EXPR *e = input->create("input" + std::to_string(i));
    outputs[tensor_id] = e;
    net->PushInput(e);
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
    if (node != nullptr) {
      net->PushOp(node);
      std::vector<EXPR *> e = (*node)(param_tensors);
      for (size_t j = 0; j < Cnode->outputIndex()->size(); j++) {
        int tensor_id = Cnode->outputIndex()->Get(j);
        outputs[tensor_id] = e.at(j);
      }
    }
  }
  std::vector<EXPR *> out;
  for (size_t i = 0; i < metaGraph->outputIndex()->size(); i++) {
    auto tensor_id = metaGraph->outputIndex()->Get(i);
    auto iter = outputs.find(tensor_id);
    if (iter == outputs.end()) {
      MS_LOG(ERROR) << "could not find source for tensor " << tensor_id;
      return nullptr;
    } else {
      net->PushOutput(iter->second);
    }
  }
  return net.release();
}

}  // namespace lite
}  // namespace mindspore
