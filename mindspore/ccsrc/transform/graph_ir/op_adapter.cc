/**
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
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
#include "transform/graph_ir/op_adapter.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace transform {
using std::static_pointer_cast;

bool OpAdapterImpl::IsCustomOp(const BaseOpPtr &op) { return false; }

Status OpAdapterImpl::GenerateCustomOpInputMap(const BaseOpPtr &op, const PrimitivePtr &prim) { return SUCCESS; }

Status OpAdapterImpl::GenerateCustomOpOutputMap(const BaseOpPtr &op, const PrimitivePtr &prim) { return SUCCESS; }

BaseOpPtr OpAdapterImpl::GenerateCustomOp(const AnfNodePtr anf) { return nullptr; }

std::string OpAdapterImpl::GetCustomOpType(const PrimitivePtr &prim) const {
  MS_EXCEPTION_IF_NULL(prim);
  auto value = prim->GetAttr("reg_op_name");
  if (value == nullptr) {
    MS_LOG(ERROR) << "Custom op has no func_type attr.";
    return "";
  }
  auto op_type = GetValue<std::string>(value);
  return op_type;
}

Status OpAdapterImpl::SetOpSubgraphFunc(const BaseOpPtr &op, int index,
                                        const std::shared_ptr<std::vector<BaseGraphPtr>> &branches) {
  MS_EXCEPTION_IF_NULL(op);
  auto it = dyn_subgraph_map_.find(index);
  if (it != dyn_subgraph_map_.end()) {
    auto size = branches->size();
    it->second.create_dyn_subgraph(op, static_cast<unsigned int>(size));
    for (size_t i = 0; i < size; i++) {
      it->second.set_subgraph(op, static_cast<unsigned int>(i), (*branches)[i]);
    }
    return SUCCESS;
  }
  return NOT_FOUND;
}

Status OpAdapterImpl::SetOpSubgraphFunc(const BaseOpPtr &op,
                                        const std::shared_ptr<std::vector<BaseGraphPtr>> &subgraphs) {
  MS_EXCEPTION_IF_NULL(op);
  if (subgraph_map_.size() != subgraphs->size()) {
    return INVALID_ARGUMENT;
  }
  for (size_t i = 0; i < subgraphs->size(); i++) {
    subgraph_map_.at(i).set_subgraph(op, (*subgraphs)[i]);
  }
  return SUCCESS;
}

Status OpAdapterImpl::SetCustomOpInput(const BaseOpPtr &op, int index, const BaseOpPtr &input) { return SUCCESS; }

Status OpAdapterImpl::SetNormalOpInput(const BaseOpPtr &op, int index, const BaseOpPtr &input) { return SUCCESS; }

int OpAdapterImpl::SetInput(const BaseOpPtr &op, int index, const BaseOpPtr &input) {
  if (IsCustomOp(op)) {
    return static_cast<int>(SetCustomOpInput(op, index, input));
  } else {
    return static_cast<int>(SetNormalOpInput(op, index, input));
  }
}

Status OpAdapterImpl::SetCustomOpInput(const BaseOpPtr &op, int index, const OutHandler &handle) { return SUCCESS; }

Status OpAdapterImpl::SetNormalOpInput(const BaseOpPtr &op, int index, const OutHandler &handle) { return SUCCESS; }

int OpAdapterImpl::SetInput(const BaseOpPtr &op, int index, const OutHandler &handle) {
  if (IsCustomOp(op)) {
    return static_cast<int>(SetCustomOpInput(op, index, handle));
  } else {
    return static_cast<int>(SetNormalOpInput(op, index, handle));
  }
}

int OpAdapterImpl::SetInput(const BaseOpPtr &op, int index,
                            const std::shared_ptr<std::vector<OutHandler>> &handler_vec) {
  return 0;
}

OutHandler OpAdapterImpl::GetOutput(const BaseOpPtr &op, int index) {
  MS_EXCEPTION_IF_NULL(op);
  if (IsCustomOp(op)) {
    return GetCustomOutput(op, index);
  }
  return GetNormalOutput(op, index);
}

OutHandler OpAdapterImpl::GetCustomOutput(const BaseOpPtr &op, int index) { return OutHandler(); }

OutHandler OpAdapterImpl::GetNormalOutput(const BaseOpPtr &op, int index) { return OutHandler(); }

Status OpAdapterImpl::UpdateSingleOutputDesc(const BaseOpPtr &op, const abstract::BaseShapePtr &shp,
                                             const TypePtr &type, const std::string &format) {
  return SUCCESS;
}

size_t OpAdapterImpl::GetCustomOpOutputSize(const BaseOpPtr &cus_op) { return 0; }

std::shared_ptr<BaseTensorDesc> OpAdapterImpl::CreateOutputDesc(const abstract::ShapePtr &shape_ptr,
                                                                const TypePtr &type, const std::string &format) {
  return nullptr;
}

Status OpAdapterImpl::UpdateMultiOutputDesc(const BaseOpPtr &op, const abstract::BaseShapePtr &shp, const TypePtr &type,
                                            const std::string &format) {
  return SUCCESS;
}

std::shared_ptr<BaseTensorDesc> OpAdapterImpl::CreateNodeDesc(const AnfNodePtr &node, const std::string &format) {
  return nullptr;
}

void OpAdapterImpl::UpdateNormalOpInputDesc(const BaseOpPtr &op, const AnfNodePtr &node, const std::string format) {
  if (op == nullptr) {
    MS_LOG(ERROR) << "op is nullptr";
    return;
  }
  MS_EXCEPTION_IF_NULL(node);

  auto inputs = node->cast<CNodePtr>()->inputs();
  for (size_t i = 1; i < inputs.size(); ++i) {
    auto it = input_map_.find(i);
    if (it != input_map_.end()) {
      auto desc = CreateNodeDesc(inputs[i], format);
      if (desc == nullptr) {
        continue;
      }

      it->second.update_input_desc(op, desc);
    }
  }
}

void OpAdapterImpl::UpdateCustomOpInputDesc(const BaseOpPtr &op, const AnfNodePtr &node, const std::string format) {
  return;
}

void OpAdapterImpl::UpdateInputDesc(const BaseOpPtr &op, const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  std::string format = GetOpIOFormat(node);
  if (IsCustomOp(op)) {
    UpdateCustomOpInputDesc(op, node, format);
  } else {
    UpdateNormalOpInputDesc(op, node, format);
  }
}

void OpAdapterImpl::UpdateOutputDesc(const BaseOpPtr &op, const abstract::BaseShapePtr &shp, const TypePtr &type,
                                     const AnfNodePtr &node) {
  return;
}

int OpAdapterImpl::SetAttr(const BaseOpPtr &op, const std::string &attr_key, const ValuePtr &attr_value) {
  auto it = attr_map_.find(attr_key);
  if (it != attr_map_.end()) {
    // switch case for each avalilable attribute type
    MS_LOG(INFO) << "Set attr: " << attr_key << "(" << it->second.name << "), value: " << attr_value->ToString();
    adpt_->AddAttrToDrawGraph(attr_key + std::string("=") + attr_value->ToString());
    it->second.set_attr(op, attr_value);
    return 0;
  }
  return static_cast<int>(NOT_FOUND);
}

int OpAdapterImpl::SetCustomOpAttr(const BaseOpPtr &op, const PrimitivePtr &prim) { return 0; }

int OpAdapterImpl::SetNormalOpAttr(const BaseOpPtr &op, const PrimitivePtr &prim) {
  MS_EXCEPTION_IF_NULL(prim);
  MS_EXCEPTION_IF_NULL(op);
  for (auto &it : attr_map_) {
    auto value = prim->GetAttr(it.first);
    if (value != nullptr) {
      // convert parts of attr to str eg. data_format or change ir attr to op attr eg. axis[0]
      (void)CheckAndConvertUtils::ConvertAttrValueToString(prim->name(), it.first, &value);
      (void)CheckAndConvertUtils::CheckIrAttrtoOpAttr(prim->name(), it.first, &value);
      // set attr from primitive
      int ret = SetAttr(op, it.first, value);
      if (ret) {
        return ret;
      }
    } else {
      // set attr from extra_attr
      auto it_extra = extra_attr_->find(it.first);
      if (it_extra != extra_attr_->end()) {
        int ret = SetAttr(op, it.first, it_extra->second);
        if (ret) {
          return ret;
        }
      }
    }
  }
  return 0;
}

int OpAdapterImpl::SetAttr(const BaseOpPtr &op, const PrimitivePtr &prim) {
  int ret = 0;
  if (IsCustomPrim(prim)) {
    ret = SetCustomOpAttr(op, prim);
  } else {
    ret = SetNormalOpAttr(op, prim);
  }
  return ret;
}

int OpAdapterImpl::SetAttr(const BaseOpPtr &op, const AnfNodePtr &node) {
  // no attribute for lonely node
  MS_EXCEPTION_IF_NULL(node);
  if (!node->isa<CNode>()) {
    return 0;
  }

  auto cnode = node->cast<CNodePtr>();
  if (cnode == nullptr) {
    return 0;
  }

  auto &inputs = cnode->inputs();
  if (inputs.empty()) {
    return 0;
  }

  // get Attr T from abstract of anfnode first,
  // if attr "T" appears in primitive, the primitive T will cover this one
  if (attr_map_.find("T") != attr_map_.end()) {
    // get dtype from inputs[1], if the node has no inputs, set the attr T with output dtype
    TypePtr type;
    if (inputs.size() > 1) {
      type = inputs[1]->Type();
    } else {
      type = node->Type();
    }
    if (type != nullptr) {
      (void)SetAttr(op, "T", MakeValue(type));
    }
  }

  // set attr from primitive and ExtraAttr
  if (IsValueNode<Primitive>(inputs[0])) {
    // set attr from primitive
    PrimitivePtr prim = GetValueNode<PrimitivePtr>(inputs[0]);
    int ret = SetAttr(op, prim);
    if (ret != 0) {
      return ret;
    }
  }

  // set attr from const input
  for (auto &it : input_attr_map_) {
    if (inputs.size() <= it.first || !inputs[it.first]->isa<ValueNode>()) {
      continue;
    }
    auto const_value = GetValueNode(inputs[it.first]);
    MS_LOG(INFO) << "Set attr: input_" << it.first << "(" << it.second.name << "), value: " << const_value->ToString();
    if (const_value->isa<None>()) {
      continue;
    }
    adpt_->AddAttrToDrawGraph(it.second.name + std::string("=") + const_value->ToString());
    it.second.set_attr(op, const_value);
  }
  return 0;
}
}  // namespace transform
}  // namespace mindspore
