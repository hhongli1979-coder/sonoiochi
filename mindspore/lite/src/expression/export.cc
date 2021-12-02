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
#include "src/expression/exportInput.h"
#include "src/expression/exportAct.h"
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

}  // namespace lite
}  // namespace mindspore