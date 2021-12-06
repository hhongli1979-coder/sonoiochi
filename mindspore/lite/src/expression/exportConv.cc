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
#include "nnacl/conv_parameter.h"
namespace mindspore {
namespace lite {

std::unique_ptr<mindspore::schema::CNodeT> ExportConv::CreateNode(Node *node, std::vector<uint32_t> inputIndex,
                                                                  std::vector<uint32_t> outputIndex) {
  ConvM *conv = static_cast<ConvM *>(node);
  auto conv_param = reinterpret_cast<const ConvParameter *>(conv->OpParam());
  auto convNode = std::make_unique<schema::CNodeT>();
  convNode->primitive = std::make_unique<schema::PrimitiveT>();
  convNode->primitive->value.type = schema::PrimitiveType_Conv2DFusion;
  auto prim = new schema::Conv2DFusionT;
  prim->pad_mode = schema::PadMode_SAME;
  prim->format = schema::Format_NHWC;
  prim->stride = {conv_param->stride_h_, conv_param->stride_w_};
  prim->kernel_size = {conv_param->kernel_h_, conv_param->kernel_w_};
  prim->dilation = {conv_param->dilation_h_, conv_param->dilation_w_};
  prim->out_channel = conv_param->output_channel_;
  prim->in_channel = conv_param->input_channel_;
  prim->group = conv_param->group_;
  convNode->primitive->value.value = prim;
  convNode->name = conv->name();
  convNode->inputIndex = inputIndex;
  convNode->outputIndex = outputIndex;
  return convNode;
}

void ExportConv::MakeEntry(Net *net, EXPR *expr) {
  ConvM *conv = static_cast<ConvM *>(expr->node());
  auto conv_param = reinterpret_cast<const ConvParameter *>(conv->OpParam());
  std::vector<uint32_t> input_idx;
  // create node input
  EXPR *input = expr->GetInput(0);
  uint32_t tensor_id = net->session()->GetOutput(input, 0);
  input_idx.push_back(tensor_id);
  // create weight tensor
  auto id = net->session()->meta_graph()->allTensors.size();
  input_idx.push_back(id);
  std::vector<int32_t> dims = {conv_param->output_channel_, static_cast<int32_t>(conv_param->kernel_h_),
                               static_cast<int32_t>(conv_param->kernel_w_), conv_param->input_channel_};
  auto weights = conv->input(1)->node();
  auto weights_data = weights->data();
  auto wtensor =
    CreateTensor(conv->name() + weights->name(), lite::NodeType_ValueNode, kNumberTypeFloat32, dims, weights_data->data());
  std::vector<uint32_t> output_idx = {static_cast<uint32_t>(id + 1)};
  // create node
  auto cnode = CreateNode(expr->node(), input_idx, output_idx);
  auto ims_tensor = ConvertTensor(*net->session()->meta_graph()->allTensors.at(tensor_id));
  auto wms_tensor = ConvertTensor(*wtensor);
  std::vector<mindspore::lite::Tensor *> inputs = {ims_tensor.get(), wms_tensor.get()};
  auto out_ms_tensor = std::make_unique<mindspore::lite::Tensor>();
  std::vector<mindspore::lite::Tensor *> outputs = {out_ms_tensor.get()};
  NodeInferShpae(*cnode, inputs, &outputs);
  // create out tensor
  auto odims = outputs[0]->shape();
  auto otensor = CreateTensor(std::to_string(id + 1), mindspore::lite::NodeType_CNode, kNumberTypeFloat32, odims);
  // push all tensors
  net->session()->meta_graph()->allTensors.emplace_back(std::move(wtensor));
  net->session()->UpdateOutput(expr);
  net->session()->meta_graph()->allTensors.emplace_back(std::move(otensor));
  // add node
  net->session()->meta_graph()->nodes.emplace_back(std::move(cnode));
}

}  // namespace lite
}  // namespace mindspore
