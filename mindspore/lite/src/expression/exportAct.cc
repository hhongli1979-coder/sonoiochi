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

#include "src/expression/exportAct.h"
#include <memory>
#include "tools/common/node_util.h"
#include "src/expression/ops.h"
namespace mindspore {
namespace lite {


std::unique_ptr<mindspore::schema::CNodeT> ExportAct::CreateNode(Node *node, std::vector<uint32_t> inputIndex,
                                                        std::vector<uint32_t> outputIndex) {

  ActM *act = static_cast<ActM *>(node);
  auto CNode = std::make_unique<schema::CNodeT>();
  CNode->primitive = std::make_unique<schema::PrimitiveT>();
  CNode->primitive->value.type = schema::PrimitiveType_Activation;
  auto prim = new schema::ActivationT;
  prim->activation_type = act->type_;
  CNode->primitive->value.value = prim;
  CNode->name = node->name();
  CNode->inputIndex = inputIndex;
  CNode->outputIndex = outputIndex;
  return CNode;
}

void ExportAct::MakeEntry(EXPR *expr) {
  
  // ReluM *relu = static_cast<ReluM *>(expr->node_);
  std::vector<uint32_t> input_idx;
  // create node input
  int input_id = common_->GetInput(expr->id(),0);
  uint32_t tensor_id = common_->GetOutput(input_id);
  input_idx.push_back(tensor_id);
  auto id = common_->meta_graph()->allTensors.size();
  std::vector<uint32_t> output_idx = {static_cast<uint32_t>(id)};
  // create node
  auto cnode = CreateNode(expr->node(), input_idx, output_idx);
  auto ims_tensor = ConvertTensor(*common_->meta_graph()->allTensors.at(tensor_id));
  std::vector<mindspore::lite::Tensor *> inputs = {ims_tensor.get()};
  auto out_ms_tensor =std::make_unique<mindspore::lite::Tensor>();
  std::vector<mindspore::lite::Tensor *> outputs = {out_ms_tensor.get()};
  NodeInferShpae(*cnode, inputs, &outputs);
  // create out tensor
  auto odims = outputs[0]->shape();
  auto otensor =
    CreateTensor(std::to_string(id), mindspore::lite::NodeType_CNode, kNumberTypeFloat32, odims);
  // push all tensors
  common_->UpdateOutput(expr->id());
  common_->meta_graph()->allTensors.emplace_back(std::move(otensor));
  // add node
  common_->meta_graph()->nodes.emplace_back(std::move(cnode));
}

}
}
