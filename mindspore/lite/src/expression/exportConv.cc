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

#include "src/expression/exportConv.h"
#include <memory>
#include "tools/common/node_util.h"
#include "src/expression/ops.h"
namespace mindspore {
namespace lite {

std::unique_ptr<mindspore::schema::CNodeT> ExportConv::CreateNode(Node *node, std::vector<uint32_t> inputIndex,
                                                                  std::vector<uint32_t> outputIndex) {
  ConvM *conv = static_cast<ConvM *>(node);
  auto convNode = std::make_unique<schema::CNodeT>();
  convNode->primitive = std::make_unique<schema::PrimitiveT>();
  convNode->primitive->value.type = schema::PrimitiveType_Conv2DFusion;
  auto prim1 = new schema::Conv2DFusionT;
  prim1->pad_mode = schema::PadMode_SAME;
  prim1->format = schema::Format_NHWC;
  prim1->stride = conv->stride_;
  prim1->kernel_size = conv->kernel_size_;
  prim1->dilation = conv->diletion_;
  prim1->out_channel = conv->out_channel_;
  prim1->in_channel = conv->in_channel_;
  convNode->primitive->value.value = prim1;
  convNode->name = conv->name();
  convNode->inputIndex = inputIndex;
  convNode->outputIndex = outputIndex;
  return convNode;
}

void ExportConv::MakeEntry(EXPR *expr) {
  ConvM *conv = static_cast<ConvM *>(expr->node_);
  std::vector<uint32_t> input_idx;
  // create node input
  int input_id = common_->input_list_[expr->id()].front();
  uint32_t tensor_id = common_->output_tensors_[input_id];
  input_idx.push_back(tensor_id);
  // create weight tensor
  auto id = common_->meta_graph_->allTensors.size();
  input_idx.push_back(id);
  std::vector<int32_t> dims = {conv->out_channel_, static_cast<int32_t>(conv->kernel_size_[0]),
                               static_cast<int32_t>(conv->kernel_size_[1]), conv->in_channel_};
  auto wtensor = CreateTensor(conv->name() + "weights", lite::NodeType_ValueNode, kNumberTypeFloat32, dims,
                              ConvertData(conv->weight().data_));
  std::vector<uint32_t> output_idx = {static_cast<uint32_t>(id + 1)};
  // create node
  auto cnode = CreateNode(expr->node_, input_idx, output_idx);
  auto wms_tensor = ConvertTensor(*wtensor);
  std::vector<mindspore::lite::Tensor *> inputs = {wms_tensor};
  auto out_ms_tensor = new mindspore::lite::Tensor();
  std::vector<mindspore::lite::Tensor *> outputs = {out_ms_tensor};
  NodeInferShape(*cnode, inputs, &outputs);
  // create out tensor
  auto odims = outputs[0]->shape();
  std::vector<uint8_t> dummy_data;
  auto otensor =
    CreateTensor(std::to_string(id + 1), mindspore::lite::NodeType_CNode, kNumberTypeFloat32, odims, dummy_data);
  // push all tensors
  common_->meta_graph_->allTensors.emplace_back(std::move(wtensor));
  common_->meta_graph_->allTensors.emplace_back(std::move(otensor));
  common_->output_tensors_[expr->id()] = common_->meta_graph_->allTensors.size() - 1;
  // add node
  common_->meta_graph_->nodes.emplace_back(std::move(cnode));
}

}  // namespace lite
}  // namespace mindspore
