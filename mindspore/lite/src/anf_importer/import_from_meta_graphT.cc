/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "operator/ops.h"
#include "src/param_value_lite.h"
#include "import_from_meta_graphT.h"
#include "utils/log_adapter.h"
#include "pipeline/static_analysis/abstract_base.h"
#include "src/anf_importer/primitive_value.h"
#include "include/errorcode.h"
#include "src/ops/ops.h"

namespace mindspore::lite {
void AnfImporterFromMetaGraphT::ConverterConstTensor() {
  MS_EXCEPTION_IF_NULL(meta_graph_);
  MS_EXCEPTION_IF_NULL(func_graph_);
  for (size_t i = 0; i < meta_graph_->allTensors.size(); i++) {
    auto &tensor = meta_graph_->allTensors.at(i);
    MS_EXCEPTION_IF_NULL(tensor);
    if (tensor->nodeType != schema::NodeType_ValueNode) {
      continue;
    }
    MS_ASSERT(tensor->dims() != nullptr);
    auto parameter = func_graph_->add_parameter();
    std::vector<int> shape;
    for (int &dim : tensor->dims) {
      shape.push_back(dim);
    }
    auto type_id = static_cast<TypeId>(tensor->dataType);
    auto abstractBase = std::make_shared<abstract::AbstractBase>();
    abstractBase->set_type(std::make_shared<Type>(type_id));
    abstractBase->set_shape(std::make_shared<abstract::Shape>(shape));
    parameter->set_abstract(abstractBase);

    ParamValueLitePtr param_value = std::make_shared<ParamValueLite>();
    MS_EXCEPTION_IF_NULL(param_value);
    param_value->set_tensor_shape(shape);
    param_value->set_tensor_type(type_id);
    if (!tensor->data.empty()) {
      auto size = tensor->data.size();
      char *tensor_data = new char[size]();
      std::memcpy(tensor_data, tensor->data.data(), size);
      MS_EXCEPTION_IF_NULL(tensor_data);
      param_value->set_tensor_addr(tensor_data);
      param_value->set_tensor_size(size);
    }
    parameter->set_default_param(param_value);
    AddNode(i, parameter);
  }
}

int AnfImporterFromMetaGraphT::ConverterCNode() {
  MS_EXCEPTION_IF_NULL(meta_graph_);
  MS_EXCEPTION_IF_NULL(func_graph_);
  for (size_t i = 0; i < meta_graph_->nodes.size(); i++) {
    auto &cNode = meta_graph_->nodes.at(i);
    MS_EXCEPTION_IF_NULL(cNode);
    // todo hangangqiang support multi-output
    auto tensor_id = cNode->outputIndex.front();
    if (nullptr != GetNode(tensor_id)) {
      continue;
    }
    auto primitive = PackPrimitive(cNode->primitive.get());
    if (primitive == nullptr) {
      MS_LOG(ERROR) << "CreatePrimitive return nullptr";
      return RET_ERROR;
    }
    auto prim =
      std::make_shared<PrimitiveValue>(lite::Primitive::CreatePrimitive(primitive));
    // delete primitive;

    auto value_node = NewValueNode(prim);
//    AddNode(tensor_id, value_node);

    std::vector<AnfNodePtr> op_inputs = {value_node};
    for (size_t j = 0; j < cNode->inputIndex.size(); j++) {
      auto node = GetNode(cNode->inputIndex.at(j));
      if (nullptr == node) {
        MS_LOG(ERROR) << "Can't find input node.";
        return RET_ERROR;
      }
      // todo: CheckInputNodeType, the first node should be op;
      op_inputs.push_back(node);
    }
    auto cnode = func_graph_->NewCNode(op_inputs);
    cnode->set_fullname_with_scope(cNode->name);
//    if (cNode->outputIndex.size() != 1) {
//      MS_LOG(ERROR) << "Only support one output node";
//      return RET_ERROR;
//    }
//    auto &outTensor = meta_graph_->allTensors.at(cNode->outputIndex.front());
//    MS_EXCEPTION_IF_NULL(outTensor);
//    auto abstractBase = std::make_shared<abstract::AbstractBase>();
//    abstractBase->set_type(std::make_shared<Type>(TypeId(outTensor->dataType)));
//    abstractBase->set_shape(std::make_shared<abstract::Shape>(outTensor->dims));
//    cnode->set_abstract(abstractBase);
    AddNode(tensor_id, cnode);
  }
  return RET_OK;
}

void AnfImporterFromMetaGraphT::AddReturnCNode() {
  MS_EXCEPTION_IF_NULL(meta_graph_);
  MS_EXCEPTION_IF_NULL(func_graph_);
  std::vector<AnfNodePtr> op_inputs;
  auto value_node = NewValueNode(prim::kPrimReturn);
  op_inputs.push_back(value_node);
  // todo hangangqiang support multi-output
  auto tensor_id = meta_graph_->outputIndex.front();
  op_inputs.push_back(GetNode(tensor_id));
  auto cnode = func_graph_->NewCNode(op_inputs);
  cnode->set_fullname_with_scope("return");
  func_graph_->set_return(cnode);
}
schema::Primitive *AnfImporterFromMetaGraphT::PackPrimitive(schema::PrimitiveT *primitiveT) {
  flatbuffers::FlatBufferBuilder builder(1024);
  auto offset = schema::Primitive::Pack(builder, primitiveT);
  builder.Finish(offset);
  auto buf = builder.GetBufferPointer();
  auto primitive = flatbuffers::GetRoot<schema::Primitive>(buf);
  return const_cast<schema::Primitive *>(primitive);
}

FuncGraphPtr AnfImporterFromMetaGraphT::GetResult() { return this->func_graph_; }
}  // namespace mindspore::lite
