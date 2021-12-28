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

#include "src/expression/export.h"
#include "src/expression/ops.h"
#include "src/common/utils.h"
#include "tools/common/node_util.h"
#include "nnacl/conv_parameter.h"
#include "include/errorcode.h"

namespace mindspore {
namespace lite {

constexpr static int kFmkVal = 3;
std::map<schema::PrimitiveType, Export *> Export::ExportReg_;

int ExportSession::Init(const std::string model_name, std::string version) {
  meta_graph_ = new (std::nothrow) mindspore::schema::MetaGraphT();
  if (meta_graph_ == nullptr) {
    MS_LOG(ERROR) << "cannot allocate meta_graph";
    return RET_ERROR;
  }
  auto sub_graph = std::make_unique<mindspore::schema::SubGraphT>();
  if (sub_graph == nullptr) {
    MS_LOG(ERROR) << "cannot allocate SubGraphT";
    return RET_ERROR;
  }
  sub_graph->name = model_name + "_subgraph";
  meta_graph_->subGraph.emplace_back(std::move(sub_graph));
  meta_graph_->fmkType = kFmkVal;
  meta_graph_->name = model_name;
  meta_graph_->version = version;
  return RET_OK;
}

std::unique_ptr<mindspore::lite::Tensor> Export::ConvertTensor(const schema::TensorT &src_tensor) {
  int32_t data_type = src_tensor.dataType;
  auto src_category = Category::CONST_TENSOR;
  std::vector<int> shape;
  for (size_t j = 0; j < src_tensor.dims.size(); j++) {
    shape.push_back(src_tensor.dims[j]);
  }
  auto dst_tensor = std::make_unique<mindspore::lite::Tensor>(
    TypeId(data_type), shape, static_cast<mindspore::Format>(src_tensor.format), src_category);
  return dst_tensor;
}

std::unique_ptr<mindspore::schema::TensorT> Export::CreateTensor(std::string name, int type, int data_type,
                                                                 const std::vector<int32_t> dims,
                                                                 std::vector<uint8_t> data) {
  auto tensorT = std::make_unique<mindspore::schema::TensorT>();
  tensorT->nodeType = type;
  tensorT->dims = dims;
  tensorT->format = mindspore::schema::Format_NHWC;
  tensorT->name = name;
  tensorT->refCount = 0;
  tensorT->offset = 0;
  tensorT->dataType = data_type;
  tensorT->data = data;
  tensorT->enableHuffmanCode = false;
  if (tensorT->nodeType == mindspore::lite::NodeType_ValueNode) {
    tensorT->data = data;
  }
  return tensorT;
}

Export *Export::Get(schema::PrimitiveType type) {
  auto exp = ExportReg_.find(type);
  if (exp == ExportReg_.end()) return nullptr;
  return exp->second;
}

std::unique_ptr<mindspore::schema::CNodeT> Export::CreateNode(Node *node, std::vector<uint32_t> inputIndex,
                                                                std::vector<uint32_t> outputIndex) {
    
    auto cnode =  std::make_unique<schema::CNodeT>();
    cnode->primitive = std::make_unique<schema::PrimitiveT>();
    cnode->primitive->value.type = node->primitive();
    cnode->name = node->name();
    cnode->inputIndex = inputIndex;
    cnode->outputIndex = outputIndex;
    return cnode;
  }



void Export::MakeEntry(ExportSession *session, Node *node) {
  std::vector<uint32_t> input_idx;
  std::vector<uint32_t> output_idx;
  std::vector<Tensor *> tinput;
  std::vector<Tensor *> toutput;

  // create node input
  size_t inputs = node->InputsNum();
  for (size_t i = 0; i < inputs; i++) {
    EXPR *ex = node->expr()->GetInput(i);
    if (ex->node()->primitive() == schema::PrimitiveType_Depend) continue;
    uint32_t id = session->GetOutput(ex);
    input_idx.push_back(id);
    auto tensor = session->meta_graph()->allTensors.at(id).get();
    auto in_ms_tensor = ConvertTensor(*tensor);
    tinput.push_back(in_ms_tensor.release());
  }
  size_t outputs = node->OutputsNum();
  size_t last_id = session->meta_graph()->allTensors.size();
  for (size_t i = 0; i < outputs; i++) {
    auto out_ms_tensor = std::make_unique<mindspore::lite::Tensor>();
    if (node->primitive() == schema::PrimitiveType_NONE) {
      auto dims = static_cast<InputM *>(node)->dims();
      out_ms_tensor->set_shape(dims);
    }
    toutput.push_back(out_ms_tensor.release());
    output_idx.push_back(last_id + i);
    session->UpdateOutput(node->expr(i), last_id + i);
  }
  if (node->primitive() != schema::PrimitiveType_NONE) {
    auto cnode = CreateNode(node, input_idx, output_idx);
    NodeInferShpae(*cnode, tinput, &toutput);
    std::remove_if(tinput.begin(), tinput.end(),[](Tensor *t) {delete t; return true;});
    session->meta_graph()->nodes.emplace_back(std::move(cnode));
    for (size_t i = 0; i < outputs; i++) {
      auto odims = toutput[i]->shape();
      auto otensor = CreateTensor(node->name() + std::to_string(i + 1), mindspore::lite::NodeType_CNode,
                                  kNumberTypeFloat32, odims);  // TODO set the type and format correctly
      session->meta_graph()->allTensors.emplace_back(std::move(otensor));
    }
  } else {
    auto input_node = reinterpret_cast<InputM *>(node);
    auto odims = input_node->dims();
    auto otensor =
      CreateTensor(node->name(), lite::NodeType_ValueNode, kNumberTypeFloat32, odims, input_node->data()->data());
    session->meta_graph()->allTensors.emplace_back(std::move(otensor));
  }
}

static ExportRegister<Export> reg(schema::PrimitiveType_NONE);



}  // namespace lite
}  // namespace mindspore