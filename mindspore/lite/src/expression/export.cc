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
#include "src/expression/exportConv.h"
#include "src/expression/topological.h"
#include "src/expression/ops.h"
#include "src/common/utils.h"
#include "src/common/log.h"
#include "nnacl/conv_parameter.h"
#include "include/errorcode.h"

namespace mindspore {
namespace lite {

constexpr static int kFmkVal = 3;

Export::~Export() {
  if (common_ != nullptr) {
    delete common_;
    common_ = nullptr;
  }
}

std::vector<int> Export::Sort(std::vector<EXPR *> vec) {
  int max = EXPR::ItemCount();
  graph_ = new TGraph(max);
  common_->vertex_.reserve(max);
  for (auto expr : vec) {
    common_->vertex_[expr->id()] = expr;
    expr->Travers([&](EXPR *e, EXPR *itr) {
      graph_->addEdge(itr->id(), e->id());
      common_->vertex_[itr->id()] = itr;
    });
  }
  return graph_->topologicalSort();
}
int Export::ExportInit(const std::string model_name, std::string version) {
  auto meta_graph_ = new (std::nothrow) mindspore::schema::MetaGraphT();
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

mindspore::lite::Tensor *Export::ConvertTensor(const schema::TensorT &src_tensor) {
  int32_t data_type = src_tensor.dataType;
  auto src_category = lite::Tensor::Category::CONST_TENSOR;
  std::vector<int> shape;
  if (src_tensor.dims.empty()) {
    MS_LOG(DEBUG) << "Dims of src_tensor is empty";
  }
  for (size_t j = 0; j < src_tensor.dims.size(); j++) {
    shape.push_back(src_tensor.dims[j]);
  }
  lite::Tensor *dst_tensor = nullptr;
  dst_tensor = new (std::nothrow)
    lite::Tensor(TypeId(data_type), shape, static_cast<mindspore::Format>(src_tensor.format), src_category);
  return dst_tensor;
}

STATUS Export::NodeInferShape(const schema::CNodeT &node, const std::vector<Tensor *> &inputs,
                              std::vector<Tensor *> *outputs) {
  flatbuffers::FlatBufferBuilder fbb(0);
  auto prim = ConvertToPrimitive(node.primitive.get(), &fbb);
  if (prim == nullptr) {
    MS_LOG(ERROR) << "get primitive failed.";
    fbb.Clear();
    return RET_ERROR;
  }
  auto parameter_gen = lite::PopulateRegistry::GetInstance()->GetParameterCreator(prim->value_type(), SCHEMA_CUR);
  if (parameter_gen == nullptr) {
    fbb.Clear();
    MS_LOG(ERROR) << "PopulateParameter return nullptr, type: " << schema::EnumNamePrimitiveType(prim->value_type());
    return RET_ERROR;
  }
  auto parameter = parameter_gen(prim);
  if (parameter == nullptr) {
    fbb.Clear();
    MS_LOG(ERROR) << "parameter is nullptr.";
    return RET_ERROR;
  }
  auto ret = KernelInferShape(inputs, *outputs, parameter);
  fbb.Clear();
  if (parameter->destroy_func_ != nullptr) {
    parameter->destroy_func_(parameter);
  }
  free(parameter);
  parameter = nullptr;
  return ret;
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

void Export::MakeMs(std::vector<EXPR *> outs) {
  auto res = Sort(outs);
  for (auto idx : res) {
    auto e = common_->vertex_[idx];
    std::cout << e->id() << " " << e->name() << std::endl;
    for (auto i : graph_->GetOutputs(idx)) {
      common_->input_list_[i].push_back(idx);
    }
    switch (e->node_->primitive()) {
      case OP_INPUT:
        break;
      case OP_CONV: {
        ExportConv exconv(this);
        exconv.MakeEntry(e);
        break;
      }
      case OP_RELU:
      case OP_DENSE:
      case OP_ADD:
      case OP_SOFTMAXCE:
        break;
    }
  }
}

}  // namespace lite
}  // namespace mindspore