/**
 * Copyright 2019-2021 Huawei Technologies Co., Ltd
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
#include "transform/graph_ir/ascend/ge_op_adapter_impl.h"
#include "utils/check_convert_utils.h"
#include "include/transform/graph_ir/ascend/util.h"

namespace mindspore {
namespace transform {
using std::make_shared;
using std::static_pointer_cast;
static uint32_t CustomInferFunc(const Operator &) { return 0; }

bool GeOpAdapterImpl::IsCustomOp(const BaseOpPtr &op) {
  auto real_op = GetRealOpPtr<Operator>(op);
  auto it = cus_input_map_->find(real_op->GetOpType());
  if (it == cus_input_map_->end()) {
    return false;
  }
  return true;
}

Status GeOpAdapterImpl::GenerateCustomOpInputMap(const BaseOpPtr &op, const PrimitivePtr &prim) {
  auto real_op = static_pointer_cast<CustomOperator>(GetRealOpPtr<Operator>(op));
  MS_EXCEPTION_IF_NULL(real_op);
  MS_EXCEPTION_IF_NULL(prim);
  // Create the map of custom op from input index to input name.
  mindspore::HashMap<int, std::string> input_map;
  auto value = prim->GetAttr("input_names");
  if (value == nullptr) {
    (*cus_output_map_)[prim->name()] = input_map;
    return NOT_FOUND;
  }

  auto input_names = GetValue<const std::vector<std::string>>(value);
  for (size_t i = 0; i < input_names.size(); ++i) {
    // input_map begin form 1
    input_map[i + 1] = input_names[i];
    real_op->CustomInputRegister(input_names[i]);
  }

  if (cus_input_map_->find(prim->name()) == cus_input_map_->end()) {
    (*cus_input_map_)[prim->name()] = input_map;
  }
  return SUCCESS;
}

Status GeOpAdapterImpl::GenerateCustomOpOutputMap(const BaseOpPtr &op, const PrimitivePtr &prim) {
  auto real_op = static_pointer_cast<CustomOperator>(GetRealOpPtr<Operator>(op));
  MS_EXCEPTION_IF_NULL(real_op);
  MS_EXCEPTION_IF_NULL(prim);
  // Create the map of custom op from output index to output name.
  mindspore::HashMap<int, std::string> output_map;
  auto value = prim->GetAttr("output_names");
  if (value == nullptr) {
    // generate a empty output_map for it
    (*cus_output_map_)[prim->name()] = output_map;
    return NOT_FOUND;
  }

  auto output_names = GetValue<const std::vector<std::string>>(value);
  for (size_t i = 0; i < output_names.size(); ++i) {
    // output_map begin form 0
    output_map[i] = output_names[i];
    real_op->CustomOutputRegister(output_names[i]);
  }

  if (cus_output_map_->find(prim->name()) == cus_output_map_->end()) {
    (*cus_output_map_)[prim->name()] = output_map;
  }
  return SUCCESS;
}

BaseOpPtr GeOpAdapterImpl::GenerateCustomOp(const AnfNodePtr anf) {
  MS_EXCEPTION_IF_NULL(anf);
  auto node = anf->cast<CNodePtr>();
  if (node == nullptr) {
    return nullptr;
  }

  if (node->inputs().empty()) {
    MS_LOG(EXCEPTION) << "length of node inputs is empty";
  }

  auto prim = GetValueNode<PrimitivePtr>(node->inputs()[0]);
  MS_EXCEPTION_IF_NULL(prim);
  auto op = make_shared<CustomOperator>(node->fullname_with_scope(), prim->name());
  auto base_op = make_shared<OpGen<Operator>>(op);
  if (GenerateCustomOpInputMap(base_op, prim) != SUCCESS) {
    MS_LOG(WARNING) << "Custom op node has no input_names, op[" << prim->name() << "].";
  }

  if (GenerateCustomOpOutputMap(base_op, prim) != SUCCESS) {
    MS_LOG(WARNING) << "Custom op node has no output_names, op[" << prim->name() << "].";
  }

  op->CustomInferFuncRegister(CustomInferFunc);

  return base_op;
}

Status GeOpAdapterImpl::SetCustomOpInput(const BaseOpPtr &op, int index, const BaseOpPtr &input) {
  auto real_op = GetRealOpPtr<Operator>(op);
  auto real_input = GetRealOpPtr<Operator>(input);
  auto it = cus_input_map_->find(real_op->GetOpType());
  if (it == cus_input_map_->end()) {
    return NOT_FOUND;
  }
  mindspore::HashMap<int, std::string> &input_map = it->second;

  if ((input_map.find(index) != input_map.end())) {
    MS_LOG(DEBUG) << "Link op " << real_input->GetName() << " to " << real_op->GetName() << ":" << input_map[index];
    (void)real_op->SetInput(input_map[index], *real_input);
    return SUCCESS;
  }
  return NOT_FOUND;
}

Status GeOpAdapterImpl::SetNormalOpInput(const BaseOpPtr &op, int index, const BaseOpPtr &input) {
  auto real_op = GetRealOpPtr<Operator>(op);
  auto real_input = GetRealOpPtr<Operator>(input);
  auto it = input_map_.find(index);
  if (input != nullptr && it != input_map_.end()) {
    MS_LOG(DEBUG) << "Link op " << real_input->GetName() << " to " << real_op->GetName() << ":" << it->second.name;
    it->second.set_op(op, input);
    return SUCCESS;
  }
  return NOT_FOUND;
}

Status GeOpAdapterImpl::SetCustomOpInput(const BaseOpPtr &op, int index, const OutHandler &handle) {
  auto real_op = static_pointer_cast<CustomOperator>(GetRealOpPtr<Operator>(op));
  MS_EXCEPTION_IF_NULL(real_op);

  auto it = cus_input_map_->find(real_op->GetOpType());
  if (it == cus_input_map_->end()) {
    return NOT_FOUND;
  }
  auto handle_op = GetRealOpPtr<Operator>(handle.op);
  mindspore::HashMap<int, std::string> &input_map = it->second;
  if ((handle_op != nullptr) && (input_map.find(index) != input_map.end())) {
    if (handle.out.empty()) {
      MS_LOG(DEBUG) << "Link op " << handle_op->GetName() << " to " << real_op->GetName() << ":" << input_map[index];
      (void)real_op->SetInput(input_map[index], *(handle_op));
    } else {
      MS_LOG(DEBUG) << "Link op " << handle_op->GetName() << ":" << handle.out << " to " << real_op->GetName() << ":"
                    << input_map[index];
      (void)real_op->SetInput(input_map[index], *(handle_op), handle.out);
    }
    return SUCCESS;
  }
  return NOT_FOUND;
}

Status GeOpAdapterImpl::SetNormalOpInput(const BaseOpPtr &op, int index, const OutHandler &handle) {
  auto real_op = GetRealOpPtr<Operator>(op);
  auto it = input_map_.find(index);
  auto handle_op = GetRealOpPtr<Operator>(handle.op);
  if ((handle_op != nullptr) && (it != input_map_.end())) {
    if (handle.out.empty()) {
      MS_LOG(DEBUG) << "Link op " << handle_op->GetName() << " to " << real_op->GetName() << ":" << it->second.name;
      it->second.set_op(op, handle.op);
    } else {
      MS_LOG(DEBUG) << "Link op " << handle_op->GetName() << ":" << handle.out << " to " << real_op->GetName() << ":"
                    << it->second.name;
      it->second.set_handle(op, handle);
    }
    return SUCCESS;
  }
  return NOT_FOUND;
}

int GeOpAdapterImpl::SetInput(const BaseOpPtr &op, int index, const BaseOpPtr &input) {
  if (IsCustomOp(op)) {
    return static_cast<int>(SetCustomOpInput(op, index, input));
  } else {
    return static_cast<int>(SetNormalOpInput(op, index, input));
  }
}

int GeOpAdapterImpl::SetInput(const BaseOpPtr &op, int index, const OutHandler &handle) {
  if (IsCustomOp(op)) {
    return static_cast<int>(SetCustomOpInput(op, index, handle));
  } else {
    return static_cast<int>(SetNormalOpInput(op, index, handle));
  }
}

int GeOpAdapterImpl::SetInput(const BaseOpPtr &op, int index,
                              const std::shared_ptr<std::vector<OutHandler>> &handler_vec) {
  MS_EXCEPTION_IF_NULL(handler_vec);
  if (IsCustomOp(op)) {
    MS_LOG(ERROR) << "Custom Op do not support dynamic input";
    return static_cast<int>(FAILED);
  }
  auto real_op = GetRealOpPtr<Operator>(op);
  auto it = dyn_input_map_.find(index);
  if (it != dyn_input_map_.end()) {
    it->second.create_dyn_input(op, static_cast<unsigned int>(handler_vec->size()));
    for (unsigned int i = 0; i < handler_vec->size(); ++i) {
      OutHandler h = (*handler_vec)[i];
      auto h_op = GetRealOpPtr<Operator>(h.op);
      if (h.out.empty()) {
        MS_LOG(DEBUG) << "Link op " << h_op->GetName() << " to " << real_op->GetName() << ":" << it->second.name;
        it->second.set_op(op, (i), h.op);
      } else {
        MS_LOG(DEBUG) << "Link op " << h_op->GetName() << ":" << h.out << " to " << real_op->GetName() << ":"
                      << it->second.name;
        it->second.set_handle(op, i, h);
      }
    }
    return 0;
  }
  return static_cast<int>(NOT_FOUND);
}

OutHandler GeOpAdapterImpl::GetOutput(const BaseOpPtr &op, int index) {
  if (IsCustomOp(op)) {
    return GetCustomOutput(op, index);
  }
  return GetNormalOutput(op, index);
}

OutHandler GeOpAdapterImpl::GetCustomOutput(const BaseOpPtr &op, int index) {
  auto real_op = GetRealOpPtr<Operator>(op);
  auto it = cus_output_map_->find(real_op->GetOpType());
  if (it == cus_output_map_->end()) {
    MS_LOG(ERROR) << "OpAdpator(" << real_op->GetName() << ") has both OUTPUT is not supported!";
    return OutHandler();
  }

  mindspore::HashMap<int, std::string> &output_map = it->second;

  if ((output_map.find(index) != output_map.end())) {
    return OutHandler(op, output_map[index]);
  }
  MS_LOG(ERROR) << "OpAdpator(" << real_op->GetName() << ") has no OUTPUT index(" << index << ")!";
  return OutHandler();
}

OutHandler GeOpAdapterImpl::GetNormalOutput(const BaseOpPtr &op, int index) {
  auto real_op = GetRealOpPtr<Operator>(op);
  if (!dyn_output_map_.empty() && !output_map_.empty()) {
    MS_LOG(ERROR) << "OpAdpator(" << real_op->GetName() << ") has both OUTPUT and DYN_OUTPUT is not supported!";
    return OutHandler();
  }
  auto it = output_map_.find(index);
  if (it != output_map_.end()) {
    return OutHandler(op, it->second.name);
  } else if (!dyn_output_map_.empty()) {
    return OutHandler(op, dyn_output_map_.begin()->second.name + std::to_string(index));
  } else {
    MS_LOG(ERROR) << "OpAdpator(" << real_op->GetName() << ") has no OUTPUT and DYN_OUTPUT index(" << index << ")!";
    return OutHandler();
  }
}

Status GeOpAdapterImpl::UpdateSingleOutputDesc(const BaseOpPtr &op, const abstract::BaseShapePtr &shp,
                                               const TypePtr &type, const std::string &format) {
  MS_EXCEPTION_IF_NULL(type);
  auto real_op = GetRealOpPtr<Operator>(op);

  auto desc = CreateOutputDesc(dyn_cast<abstract::Shape>(shp), type, format);
  if (desc == nullptr) {
    MS_LOG(ERROR) << "Update output descriptor failed!";
    return FAILED;
  }

  if (IsCustomOp(op)) {
    if (cus_output_map_->find(real_op->GetOpType()) == cus_output_map_->end() ||
        ((*cus_output_map_)[real_op->GetOpType()].empty())) {
      MS_LOG(ERROR) << "This op does not create custom output map";
      return FAILED;
    }
    auto cus_op = std::dynamic_pointer_cast<CustomOperator>(real_op);
    MS_EXCEPTION_IF_NULL(cus_op);
    mindspore::HashMap<int, std::string> output_map = (*cus_output_map_)[real_op->GetOpType()];
    (void)cus_op->UpdateOutputDesc(output_map[0], *(static_pointer_cast<TensorDescGen<GeTensorDesc>>(desc)->Get()));
  } else {
    if (output_map_.empty()) {
      MS_LOG(INFO) << "This op does not have output map";
      return FAILED;
    }
    output_map_.begin()->second.update_out_desc(op, desc);
  }
  return SUCCESS;
}

size_t GeOpAdapterImpl::GetCustomOpOutputSize(const BaseOpPtr &cus_op) {
  auto real_op = GetRealOpPtr<Operator>(cus_op);
  if (cus_output_map_->find(real_op->GetOpType()) == cus_output_map_->end()) {
    MS_LOG(ERROR) << "This op does not create custom output map";
    return 0;
  }
  size_t output_size = (*cus_output_map_)[real_op->GetOpType()].size();
  return output_size;
}

std::shared_ptr<BaseTensorDesc> GeOpAdapterImpl::CreateOutputDesc(const abstract::ShapePtr &shape_ptr,
                                                                  const TypePtr &type, const std::string &format) {
  if (type == nullptr) {
    MS_LOG(ERROR) << "Type ptr is nullptr";
    return nullptr;
  }

  TypeId me_type = type->type_id();
  if (kObjectTypeTensorType == me_type) {
    me_type = dyn_cast<TensorType>(type)->element()->type_id();
  }

  auto ge_tensor_desc =
    TransformUtil::GetGeTensorDesc((shape_ptr == nullptr) ? ShapeVector{} : shape_ptr->shape(), me_type, format);
  return make_shared<TensorDescGen<GeTensorDesc>>(ge_tensor_desc);
}

Status GeOpAdapterImpl::UpdateMultiOutputDesc(const BaseOpPtr &op, const abstract::BaseShapePtr &shp,
                                              const TypePtr &type, const std::string &format) {
  auto tuple_shp = dyn_cast<abstract::TupleShape>(shp);
  MS_EXCEPTION_IF_NULL(tuple_shp);

  size_t output_size = 0;
  bool is_custom_op = IsCustomOp(op);
  if (is_custom_op) {
    output_size = GetCustomOpOutputSize(op);
  } else {
    output_size = output_map_.size();
  }

  if (output_size == 0) {
    MS_LOG(INFO) << "This op does not have output map";
    return FAILED;
  }

  if (output_size != tuple_shp->shape().size()) {
    MS_LOG(ERROR) << "output_map is not equal to tuple_shape size";
    return FAILED;
  }

  for (size_t i = 0; i < tuple_shp->shape().size(); ++i) {
    auto tuple_type = dyn_cast<Tuple>(type);
    MS_EXCEPTION_IF_NULL(tuple_type);
    TypePtr type_elem = tuple_type->elements()[i];

    auto desc = CreateOutputDesc(dyn_cast<abstract::Shape>(tuple_shp->shape()[i]), type_elem, format);
    if (desc == nullptr) {
      MS_LOG(ERROR) << "Create output descriptor failed!";
      return FAILED;
    }

    auto real_op = GetRealOpPtr<Operator>(op);
    if (is_custom_op) {
      std::shared_ptr<CustomOperator> cus_op = std::dynamic_pointer_cast<CustomOperator>(real_op);
      (void)cus_op->UpdateOutputDesc((*cus_output_map_)[real_op->GetOpType()][i],
                                     *(static_pointer_cast<TensorDescGen<GeTensorDesc>>(desc)->Get()));
    } else {
      auto it = output_map_.find(i);
      if (it != output_map_.end()) {
        it->second.update_out_desc(op, desc);
      }
    }
  }
  return SUCCESS;
}

std::shared_ptr<BaseTensorDesc> GeOpAdapterImpl::CreateNodeDesc(const AnfNodePtr &node, const std::string &format) {
  MS_EXCEPTION_IF_NULL(node);
  TypeId me_type = node->Type()->type_id();
  if (kObjectTypeTensorType == me_type) {
    me_type = dyn_cast<TensorType>(node->Type())->element()->type_id();
  }
  if (me_type <= kNumberTypeBegin || me_type >= kNumberTypeEnd) {
    return nullptr;
  }

  std::vector<int64_t> shape;
  auto shape_ptr = dyn_cast<abstract::Shape>(node->Shape());
  if (shape_ptr != nullptr) {
    shape = shape_ptr->shape();
  }

  auto desc = TransformUtil::GetGeTensorDesc(shape, me_type, format);
  if (desc == nullptr) {
    MS_LOG(ERROR) << "Update output descriptor failed!";
    return nullptr;
  }

  return make_shared<TensorDescGen<GeTensorDesc>>(desc);
}

void GeOpAdapterImpl::UpdateNormalOpInputDesc(const BaseOpPtr &op, const AnfNodePtr &node, const std::string format) {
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

void GeOpAdapterImpl::UpdateCustomOpInputDesc(const BaseOpPtr &op, const AnfNodePtr &node, const std::string format) {
  if (op == nullptr) {
    MS_LOG(ERROR) << "op is nullptr";
    return;
  }
  MS_EXCEPTION_IF_NULL(node);
  auto real_op = GetRealOpPtr<Operator>(op);
  if (cus_input_map_->find(real_op->GetOpType()) == cus_input_map_->end() ||
      ((*cus_input_map_)[real_op->GetOpType()].empty())) {
    MS_LOG(ERROR) << "This op does not create custom input map";
    return;
  }

  mindspore::HashMap<int, std::string> &input_map = (*cus_input_map_)[real_op->GetOpType()];
  auto inputs = node->cast<CNodePtr>()->inputs();
  for (size_t i = 1; i < inputs.size(); ++i) {
    if (input_map.find(i) != input_map.end()) {
      auto desc = CreateNodeDesc(inputs[i], format);
      if (desc == nullptr) {
        continue;
      }
      (void)real_op->UpdateInputDesc(input_map[i], *(static_pointer_cast<TensorDescGen<GeTensorDesc>>(desc)->Get()));
    }
  }
}

void GeOpAdapterImpl::UpdateInputDesc(const BaseOpPtr &op, const AnfNodePtr &node) {
  std::string format = GetOpIOFormat(node);
  if (IsCustomOp(op)) {
    UpdateCustomOpInputDesc(op, node, format);
  } else {
    UpdateNormalOpInputDesc(op, node, format);
  }
}

void GeOpAdapterImpl::UpdateOutputDesc(const BaseOpPtr &op, const abstract::BaseShapePtr &shp, const TypePtr &type,
                                       const AnfNodePtr &node) {
  if (op == nullptr) {
    MS_LOG(ERROR) << "op is nullptr";
    return;
  }
  MS_EXCEPTION_IF_NULL(node);
  auto real_op = GetRealOpPtr<Operator>(op);
  MS_LOG(INFO) << "Op name is " << real_op->GetName() << " anf is " << node->DebugString();

  auto normal_shape_ptr = dyn_cast<abstract::Shape>(shp);
  auto no_shape_ptr = dyn_cast<abstract::NoShape>(shp);
  std::string format = GetOpIOFormat(node);

  if ((normal_shape_ptr != nullptr) || (no_shape_ptr != nullptr)) {
    if (UpdateSingleOutputDesc(op, shp, type, format) != SUCCESS) {
      return;
    }
  } else if (dyn_cast<abstract::TupleShape>(shp) != nullptr) {
    if (UpdateMultiOutputDesc(op, shp, type, format) != SUCCESS) {
      return;
    }
  } else {
    MS_LOG(WARNING) << "Update output desc failed, unknown output shape type";
    return;
  }
  MS_EXCEPTION_IF_NULL(node);
  if (!node->isa<CNode>()) {
    return;
  }

  // Need to update input_desc while the output_desc is updated
  UpdateInputDesc(op, node);
}

int GeOpAdapterImpl::SetCustomOpAttr(const BaseOpPtr &op, const PrimitivePtr &prim) {
  enum ValueType {
    SINGLE_VALUE = 0,
    SEQUEUE_VALUE,
    UNKNOWN_VALUE,
  };

  MS_EXCEPTION_IF_NULL(prim);
  MS_EXCEPTION_IF_NULL(op);
  auto real_op = GetRealOpPtr<Operator>(op);
  auto cus_op = std::dynamic_pointer_cast<CustomOperator>(real_op);
  ValueType value_type = SINGLE_VALUE;
  for (auto item : prim->attrs()) {
    if (item.second->isa<Int32Imm>()) {
      (void)cus_op->SetAttr(item.first, GetValue<int64_t>(item.second));
    } else if (item.second->isa<StringImm>()) {
      (void)cus_op->SetAttr(item.first, GetValue<std::string>(item.second));
    } else if (item.second->isa<BoolImm>()) {
      (void)cus_op->SetAttr(item.first, GetValue<bool>(item.second));
    } else if (item.second->isa<FP32Imm>()) {
      (void)cus_op->SetAttr(item.first, GetValue<float>(item.second));
    } else if (item.second->isa<ValueSequence>()) {
      value_type = SEQUEUE_VALUE;
      auto val_seq = item.second->cast<ValueSequencePtr>();
      if ((*val_seq)[0]->isa<StringImm>()) {
        (void)cus_op->SetAttr(item.first, GetValue<const std::vector<std::string>>(item.second));
      } else if ((*val_seq)[0]->isa<FP32Imm>()) {
        (void)cus_op->SetAttr(item.first, GetValue<const std::vector<float>>(item.second));
      } else if ((*val_seq)[0]->isa<Int64Imm>()) {
        (void)cus_op->SetAttr(item.first, GetValue<const std::vector<int64_t>>(item.second));
      } else if ((*val_seq)[0]->isa<BoolImm>()) {
        (void)cus_op->SetAttr(item.first, GetValue<const std::vector<bool>>(item.second));
      } else {
        MS_LOG(EXCEPTION) << "Unsupported custom attribute type in adaptor, prim name: " << prim->name()
                          << ", attr name: " << item.first << ", value: " << item.second->ToString();
      }
    } else {
      MS_LOG(WARNING) << "Unsupported custom attribute type in adaptor, prim name: " << prim->name()
                      << ", attr name: " << item.first << ", value: " << item.second->ToString();
      return static_cast<int>(NOT_FOUND);
    }

    if (value_type == SINGLE_VALUE) {
      adpt_->AddAttrToDrawGraph(item.first + std::string("=") + item.second->ToString());
    } else if (value_type == SEQUEUE_VALUE) {
      adpt_->AddAttrToDrawGraph(item.first + std::string("=") + "[...]");
    }
  }
  return 0;
}
}  // namespace transform
}  // namespace mindspore
