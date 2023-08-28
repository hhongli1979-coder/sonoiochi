/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "pipeline/pynative/grad/dynamic_shape.h"
#include "pipeline/pynative/pynative_utils.h"
namespace mindspore {
namespace {
#define PrintCompareNodeInfo(new_node_info, old_node_info)                                                             \
  MS_LOG(DEBUG) << "Graph is dynamic, new node info value: "                                                           \
                << (new_node_info.value != nullptr ? new_node_info.value->ToString() : "")                             \
                << " grad type: " << new_node_info.grad_type                                                           \
                << " old node info value: " << (old_node_info.value != nullptr ? old_node_info.value->ToString() : "") \
                << " grad type: " << old_node_info.grad_type;

std::vector<AnfNodePtr> SuccDeeperCNode(const AnfNodePtr &node) {
  std::vector<AnfNodePtr> vecs;
  if (node == nullptr) {
    return vecs;
  }
  auto graph = GetValuePtr<FuncGraph>(node);
  if (graph != nullptr) {
    auto &ret = graph->return_node();
    if (ret != nullptr) {
      vecs.push_back(ret);
    }
  } else if (node->isa<CNode>()) {
    auto cnode = node->cast<CNodePtr>();
    for (size_t i = 1; i < cnode->size(); ++i) {
      auto input = cnode->input(i);
      if (input->isa<CNode>()) {
        vecs.push_back(input);
      }
    }
  }
  return vecs;
}

}  // namespace
namespace pynative {
namespace {
const size_t kMaxCacheDynamicShapeCellNum = 2;

bool IsShapeVectorEqual(const ShapeVector &v1, const ShapeVector &v2, ShapeVector *unknown_shape_vec) {
  if (v1.size() == 1 && v1[0] == abstract::Shape::kShapeRankAny) {
    return true;
  }
  if (v1.size() != v2.size()) {
    (void)unknown_shape_vec->emplace_back(abstract::Shape::kShapeRankAny);
    return false;
  }
  bool ret = true;
  *unknown_shape_vec = v1;
  for (size_t i = 0; i < v1.size(); ++i) {
    if (v1[i] != v2[i] && v1[i] != -1) {
      (*unknown_shape_vec)[i] = abstract::Shape::kShapeDimAny;
      ret = false;
    }
  }
  return ret;
}
bool CheckShapeEqual(const abstract::BaseShapePtr &old_base_shape, const abstract::BaseShapePtr &new_base_shape, bool need_update_abs) {
  if (old_base_shape->isa<abstract::Shape>() && new_base_shape->isa<abstract::Shape>()) {
    ShapeVector unknown_shape_vec;
    auto old_shape = old_base_shape->cast<abstract::ShapePtr>();
    auto new_shape = new_base_shape->cast<abstract::ShapePtr>();
    bool is_shape_equal = IsShapeVectorEqual(old_shape->shape(), new_shape->shape(), &unknown_shape_vec);
    if (!is_shape_equal) {
      if (need_update_abs) {
        old_shape->set_shape(unknown_shape_vec);
      }
      return false;
    }
    return true;
  } else if (old_base_shape->isa<abstract::SequenceShape>() && new_base_shape->isa<abstract::SequenceShape>()) {
    auto old_sequence_shape = old_base_shape->cast<abstract::SequenceShapePtr>();
    auto new_sequence_shape = new_base_shape->cast<abstract::SequenceShapePtr>();
    if (old_sequence_shape->size() != new_sequence_shape->size()) {
      return false;
    }
    bool ret = true;
    for (size_t i = 0; i < old_sequence_shape->size(); ++i) {
      ret = ret && CheckShapeEqual(old_sequence_shape->shape()[i], new_sequence_shape->shape()[i], need_update_abs);
    }
    return ret;
  }
  MS_LOG(DEBUG) << "Old base shape: " << old_base_shape << " new base shape" << new_base_shape;
  return false;
}

bool CompareAndUpdateAbs(const AbstractBasePtr &old_abs, const AbstractBasePtr &new_abs, bool need_update_abs) {
  if (old_abs == new_abs) {
    return false;
  }
  if (old_abs == nullptr || new_abs == nullptr) {
    MS_LOG(DEBUG) << "Graph is dynamic, old_abs is different with new_abs";
    return true;
  }
  if (!common::IsEqual(old_abs->BuildType(), new_abs->BuildType())) {
    MS_LOG(DEBUG) << "Graph is dynamic, old_abs is different with new_abs, old abs: " << old_abs->ToString()
                  << " new abs: " << new_abs->ToString();
    return true;
  }
  auto old_base_shape = old_abs->BuildShape();
  auto new_base_shape = new_abs->BuildShape();
  return !CheckShapeEqual(old_base_shape, new_base_shape, need_update_abs);
}

bool IsValuePtrEqual(const ValuePtr &v1, const ValuePtr &v2) {
  if (v1 == v2) {
    return true;
  }
  if (v1 == nullptr || v2 == nullptr) {
    return false;
  }
  if (v1->isa<tensor::Tensor>() && v2->isa<tensor::Tensor>()) {
    return v1->cast<tensor::TensorPtr>()->ValueEqual(*(v2->cast<tensor::TensorPtr>()));
  }
  return *v1 == *v2;
}

bool IsParamInfoEqual(const AnfNodePtr &new_node, const AnfNodePtr &old_node) {
  MS_EXCEPTION_IF_NULL(new_node);
  MS_EXCEPTION_IF_NULL(old_node);
  if (new_node->isa<Parameter>() != old_node->isa<Parameter>()) {
    if (!old_node->isa<ValueNode>()) {
      MS_LOG(DEBUG) << "new_node is parameter, old node is neither parameter nor value node, new node"
                    << new_node->DebugString() << " old node:" << old_node->DebugString();
      return false;
    }
    auto old_tensor = GetValueNode<tensor::TensorPtr>(old_node);
    MS_EXCEPTION_IF_NULL(old_tensor);
    auto new_tensor = PyNativeAlgo::Common::GetTensorFromParam(new_node);
    MS_EXCEPTION_IF_NULL(new_tensor);
    if (new_tensor->id() != old_tensor->id()) {
      MS_LOG(DEBUG) << "Parameter tensor is changed, new tensor id:" << new_tensor->id()
                    << ", old tensor id:" << old_tensor->id();
      return false;
    }
    return true;
  }
  const auto &p1 = new_node->cast<ParameterPtr>();
  const auto &p2 = old_node->cast<ParameterPtr>();
  MS_EXCEPTION_IF_NULL(p1);
  MS_EXCEPTION_IF_NULL(p2);
  auto param_info1 = p1->param_info();
  auto param_info2 = p2->param_info();
  if (param_info1 == param_info2) {
    return true;
  }
  if (param_info1 == nullptr || param_info2 == nullptr || param_info1->key() != param_info2->key()) {
    MS_LOG(DEBUG) << "new param_info key is different with old param_info key, new param_info key:"
                  << (param_info1 == nullptr ? 0 : param_info1->key())
                  << ", old param_info key:" << (param_info2 == nullptr ? 0 : param_info2->key());
    return false;
  }

  return true;
}

bool IsDynamicDetectAbsChange(const AbstractBasePtr &old_abs, const AbstractBasePtr &new_abs) {
  if (old_abs == new_abs) {
    return false;
  }
  if (old_abs == nullptr || new_abs == nullptr) {
    MS_LOG(DEBUG) << "Graph is dynamic, old_abs is different with new_abs";
    return true;
  }
  if (!common::IsEqual(old_abs->BuildType(), new_abs->BuildType()) ||
      !common::IsEqual(old_abs->BuildShape(), new_abs->BuildShape())) {
    MS_LOG(DEBUG) << "Graph is dynamic, old_abs is different with new_abs, old abs: " << old_abs->ToString()
                  << " new abs: " << new_abs->ToString();
    return true;
  }
  return false;
}

bool IsDynamicDetectAbsChange(const abstract::AbstractBasePtrList &node_abs,
                              const abstract::AbstractBasePtrList &old_node_abs) {
  if (node_abs.size() != old_node_abs.size()) {
    MS_LOG(DEBUG) << "Graph is dynamic, node_abs size: " << node_abs.size()
                  << " old_node_abs size: " << old_node_abs.size();
    return true;
  }
  for (size_t i = 0; i < node_abs.size(); ++i) {
    if (IsDynamicDetectAbsChange(node_abs[i], old_node_abs[i])) {
      return true;
    }
  }
  return false;
}

bool IsDynamicDetectPrimChange(const PrimitivePtr &old_prim, const PrimitivePtr &new_prim) {
  if (old_prim == nullptr && new_prim == nullptr) {
    return false;
  }
  if (new_prim != nullptr && old_prim != nullptr) {
    return !common::IsEqual(old_prim, new_prim);
  }
  return true;
}

bool GetUnknownShape(const ShapeVector &cur_shape, const ShapeVector &pre_top_cell_shape, ShapeVector *new_shape) {
  // Dynamic rank
  if (cur_shape.size() != pre_top_cell_shape.size()) {
    MS_LOG(INFO) << "Cur shape size " << cur_shape.size() << " is not equal to top cell arg shape size "
                 << pre_top_cell_shape.size();
    (void)new_shape->emplace_back(abstract::Shape::kShapeRankAny);
    return true;
  }
  // Dynamic shape
  for (size_t j = 0; j < cur_shape.size(); ++j) {
    if (cur_shape[j] == pre_top_cell_shape[j]) {
      (void)new_shape->emplace_back(cur_shape[j]);
    } else {
      (void)new_shape->emplace_back(abstract::Shape::kShapeDimAny);
    }
  }
  // All shape can not be actual, which indicates static shape.
  bool is_all_actual =
    std::all_of(new_shape->begin(), new_shape->end(), [](int64_t s) { return s != abstract::Shape::kShapeDimAny; });
  if (is_all_actual) {
    MS_LOG(DEBUG) << "All shape are actual, is static shape. Cur shape " << cur_shape << ", elem shape "
                  << pre_top_cell_shape << ", and new shape is " << new_shape;
    return false;
  }
  return true;
}

bool IsMatch(const ShapeVector &cur_shape, const ShapeVector &pre_top_cell_shape) {
  if (cur_shape.size() != pre_top_cell_shape.size()) {
    MS_LOG(DEBUG) << "Cur shape size " << cur_shape.size() << " is not equal to pre top cell arg shape size "
                  << pre_top_cell_shape.size();
    return false;
  }
  // Dynamic rank or dynamic shape
  for (size_t i = 0; i < cur_shape.size(); ++i) {
    if (cur_shape[i] != pre_top_cell_shape[i] && (pre_top_cell_shape[i] != abstract::Shape::kShapeRankAny &&
                                                  pre_top_cell_shape[i] != abstract::Shape::kShapeDimAny)) {
      MS_LOG(DEBUG) << "Cur shape " << cur_shape[i] << " can not match pre top cell shape " << pre_top_cell_shape[i];
      return false;
    }
  }
  return true;
}
}  // namespace

bool DynamicDetect::IsNeedSaveDynamicDetectNodes(const TopCellInfoPtr &top_cell, bool use_dynamic_shape_process) {
  if (use_dynamic_shape_process) {
    // top cell is already dynamic shape, no need save nodes.
    return false;
  }
  MS_EXCEPTION_IF_NULL(top_cell);
  auto cell_iter = cell_id_with_dynamic_detect_nodes_.find(top_cell->obj_id_with_grad_order());
  if (cell_iter == cell_id_with_dynamic_detect_nodes_.end()) {
    // Cell is not found in cell_id_with_dynamic_detect_nodes_, need save nodes first.
    return true;
  }

  const auto &cell_infos = cell_iter->second;
  if (cell_infos.size() == 1) {
    // top_cell->cell_id() is cell id with inputs shape, if cell id in cell_id_with_dynamic_detect_nodes_
    // id same with top_cell->cell_id(), no need save nodes.
    return cell_infos.begin()->first != top_cell->cell_id();
  } else if (cell_infos.size() == kMaxCacheDynamicShapeCellNum) {
    auto cell_infos_iter = cell_infos.find(top_cell->cell_id());
    if (cell_infos_iter == cell_infos.end()) {
      // cell_id_with_dynamic_detect_nodes_ has two cell id already, current cell is is different
      // with them. So set_use_dynamic_shape_process for top cell.
      top_cell->set_use_dynamic_shape_process(true);
      (void)cell_id_with_dynamic_detect_nodes_.erase(top_cell->obj_id_with_grad_order());
      MS_LOG(INFO) << "Set use_dynamic_shape_process: " << use_dynamic_shape_process << ", already cached "
                   << cell_infos.size() << " top cell, cur top cell shape is different:" << top_cell->cell_id();
    }
  } else {
    MS_LOG(EXCEPTION) << "cell_info.size():" << cell_infos.size() << " is invalid";
  }
  return false;
}

void DynamicDetect::SaveDynamicDetectNodeInfoInFirstTime(const TopCellInfoPtr &top_cell,
                                                         const DynamicDetectNodeInfoPtr &node, size_t node_idx) {
  MS_EXCEPTION_IF_NULL(node);
  (void)cell_id_with_dynamic_detect_nodes_[top_cell->obj_id_with_grad_order()][top_cell->cell_id()].emplace_back(node);
  MS_LOG(DEBUG) << "Save node " << (node->op_prim != nullptr ? node->op_prim->name() : "")
                << " firstly, node_idx: " << node_idx << ", is_jit_node: " << node->is_graph_node
                << ", graph_phase:" << node->graph_phase
                << " obj_id_with_grad_order:" << top_cell->obj_id_with_grad_order()
                << ", cell id:" << top_cell->cell_id();
}

bool DynamicDetect::IsDynamicDetectInputChange(const std::vector<std::pair<std::string, NodeInfo>> &old_inputs,
                                               const std::vector<std::pair<std::string, NodeInfo>> &new_inputs) {
  if (old_inputs.size() != new_inputs.size()) {
    MS_LOG(DEBUG) << "Graph is dynamic, old_inputs size: " << old_inputs.size()
                  << "new_inputs size: " << new_inputs.size();
    return true;
  }
  for (size_t i = 0; i < old_inputs.size(); ++i) {
    std::string old_tensor_idx = old_inputs[i].first;
    auto old_node_info = old_inputs[i].second;
    std::string new_tensor_idx = new_inputs[i].first;
    auto new_node_info = new_inputs[i].second;
    if (old_tensor_idx != new_tensor_idx) {
      MS_LOG(DEBUG) << "Graph is dynamic, old_tensor_idx: " << old_tensor_idx << "new_tensor_idx: " << new_tensor_idx;
      return true;
    }
    if (IsDynamicDetectNodeInfoChange(old_node_info, new_node_info)) {
      PrintCompareNodeInfo(new_node_info, old_node_info);
      return true;
    }
  }
  return false;
}

bool DynamicDetect::IsDynamicDetectNodeInfoChange(const NodeInfo &old_node_info, const NodeInfo &new_node_info) {
  if (new_node_info.grad_type == TensorGradType::kParameter &&
      (old_node_info.grad_type == TensorGradType::kParameter || old_node_info.grad_type == TensorGradType::kConstant)) {
    MS_EXCEPTION_IF_NULL(new_node_info.value);
    MS_EXCEPTION_IF_NULL(old_node_info.value);
    auto new_tensor = new_node_info.value->cast<tensor::TensorPtr>();
    MS_EXCEPTION_IF_NULL(new_tensor);
    auto old_tensor = old_node_info.value->cast<tensor::TensorPtr>();
    MS_EXCEPTION_IF_NULL(old_tensor);
    if (new_tensor->id() != old_tensor->id()) {
      PrintCompareNodeInfo(new_node_info, old_node_info);
      return true;
    }
    return false;
  }
  if (new_node_info.grad_type != old_node_info.grad_type) {
    MS_LOG(DEBUG) << "Graph is dynamic, new node info grad type: " << new_node_info.grad_type
                  << " old node info grad type: " << old_node_info.grad_type;
    return true;
  }
  if (new_node_info.grad_type == TensorGradType::kOpOutput && new_node_info.op_index != old_node_info.op_index) {
    MS_LOG(DEBUG) << "Graph is dynamic, new node info op_index: " << new_node_info.op_index
                  << " old node info op_index: " << old_node_info.op_index;
    return true;
  }
  return ProcessTensorInfo(old_node_info, new_node_info);
}

void DynamicDetect::BuildDynamicDetectNodeInput(const ValuePtr &input,
                                                std::vector<std::pair<std::string, NodeInfo>> *node_inputs,
                                                const std::string &value_idx) {
  if (input->isa<tensor::Tensor>()) {
    NodeInfo node_info;
    auto tensor = input->cast<tensor::TensorPtr>();
    MS_EXCEPTION_IF_NULL(tensor);
    (void)node_inputs->emplace_back(AddNodeInfo(tensor, value_idx));
  } else if (input->isa<ValueSequence>()) {
    auto value_sequence = input->cast<ValueSequencePtr>();
    for (size_t i = 0; i < value_sequence->value().size(); ++i) {
      const string &cur_idx = value_idx + std::to_string(i);
      BuildDynamicDetectNodeInput(value_sequence->value()[i], node_inputs, cur_idx);
    }
  } else if (input->isa<stub::StubNode>()) {
    auto stub_node = input->cast<stub::StubNodePtr>();
    MS_EXCEPTION_IF_NULL(stub_node);
    BuildDynamicDetectNodeInput(stub_node->WaitValue(), node_inputs, value_idx);
  } else {
    NodeInfo node_info;
    node_info.grad_type = TensorGradType::kConstant;
    node_info.value = input;
    (void)node_inputs->emplace_back(std::make_pair(value_idx, node_info));
  }
}

bool DynamicDetect::IsNodeDynamic(const TopCellInfoPtr &top_cell, const DynamicDetectNodeInfoPtr &node,
                                  size_t node_idx) {
  MS_EXCEPTION_IF_NULL(node);
  MS_LOG(DEBUG) << "Check node " << (node->op_prim != nullptr ? node->op_prim->name() : "") << " node_idx: " << node_idx
                << ", is_jit_node: " << node->is_graph_node << ", graph_phase:" << node->graph_phase
                << " obj_id_with_grad_order:" << top_cell->obj_id_with_grad_order()
                << ", cell id:" << top_cell->cell_id();
  const auto &dynamic_nodes =
    cell_id_with_dynamic_detect_nodes_[top_cell->obj_id_with_grad_order()][top_cell->cell_id()];
  if (node_idx >= dynamic_nodes.size()) {
    MS_LOG(DEBUG) << "Old dynamic_nodes size: " << dynamic_nodes.size() << ", cur node_idx is: " << node_idx
                  << ", graph is dynamic.";
    return true;
  }

  // 1.Detect jit phase
  const DynamicDetectNodeInfoPtr &old_node_info = dynamic_nodes[node_idx];
  if (node->is_graph_node) {
    if (!old_node_info->is_graph_node || node->graph_phase != old_node_info->graph_phase) {
      MS_LOG(DEBUG) << "Graph is dynamic, old is_graph_node: " << old_node_info->is_graph_node
                    << " new is_graph_node: " << node->is_graph_node << " old graph_phase "
                    << old_node_info->graph_phase << " new graph_phase: " << node->graph_phase;
      return true;
    }
    return false;
  }

  if (IsDynamicDetectPrimChange(old_node_info->op_prim, node->op_prim)) {
    MS_LOG(DEBUG) << "Graph is dynamic, old node prim: " << old_node_info->op_prim->name()
                  << " new node prim: " << (node->op_prim != nullptr ? node->op_prim->name() : "")
                  << " node_idx: " << node_idx;
    return true;
  }

  // Compare input
  if (IsDynamicDetectInputChange(old_node_info->inputs, node->inputs)) {
    return true;
  }

  // Compare input abs
  if (IsDynamicDetectAbsChange(old_node_info->input_abs, node->input_abs)) {
    return true;
  }

  // Compare out abs
  if (IsDynamicDetectAbsChange(old_node_info->out_abs, node->out_abs)) {
    return true;
  }
  return false;
}

std::vector<std::pair<std::string, NodeInfo>> NodeDynamicDetect::BuildDynamicDetectNodeInputs(
  const ValuePtrList &inputs) {
  std::vector<std::pair<std::string, NodeInfo>> node_inputs;
  for (size_t i = 0; i < inputs.size(); ++i) {
    const string &tensor_idx = std::to_string(i);
    BuildDynamicDetectNodeInput(inputs[i], &node_inputs, tensor_idx);
  }
  return node_inputs;
}

bool NodeDynamicDetect::ProcessTensorInfo(const NodeInfo &old_node_info, const NodeInfo &new_node_info) {
  if (new_node_info.grad_type == TensorGradType::kConstant &&
      !IsValuePtrEqual(new_node_info.value, old_node_info.value)) {
    PrintCompareNodeInfo(new_node_info, old_node_info);
    return true;
  }
  return false;
}

bool NodeDynamicDetect::CheckNodeDynamic(const TopCellInfoPtr &top_cell, const ValuePtrList &inputs,
                                         const DynamicDetectNodeInfoPtr &node) {
  std::unique_lock<std::mutex> lock(async_mutex_);
  MS_EXCEPTION_IF_NULL(top_cell);
  if (top_cell->use_dynamic_shape_process() || is_graph_dynamic_) {
    top_cell->IncreaseOpIndex();
    return true;
  }

  const size_t node_idx = top_cell->op_index();
  // Get input
  node->inputs = BuildDynamicDetectNodeInputs(inputs);
  top_cell->IncreaseOpIndex();
  if (top_cell->is_need_save_dynamic_detect_nodes()) {
    SaveDynamicDetectNodeInfoInFirstTime(top_cell, node, node_idx);
    // The net is regarded as a static net by default in the first time.
    return false;
  }
  bool use_dynamic_shape_process = IsNodeDynamic(top_cell, node, node_idx);
  if (use_dynamic_shape_process) {
    MS_LOG(INFO) << "Prim: " << node->op_prim->name() << node_idx
                 << " set use_dynamic_shape_process: " << use_dynamic_shape_process;
    top_cell->set_use_dynamic_shape_process(use_dynamic_shape_process);
    is_graph_dynamic_ = true;
    py::gil_scoped_acquire gil_acquire;
    (void)cell_id_with_dynamic_detect_nodes_.erase(top_cell->obj_id_with_grad_order());
    auto context = MsContext::GetInstance();
    MS_EXCEPTION_IF_NULL(context);
    if (context->get_param<bool>(MS_CTX_ENABLE_PYNATIVE_SYNCHRONIZE)) {
      MS_LOG(WARNING) << "Detect dynamic shape or dynamic graph structure, the python stack is:";
      py::gil_scoped_acquire acquire_gil;
      py::exec(R"(
                  import traceback
                  traceback.print_stack()
                  )");
    }
  }
  return use_dynamic_shape_process;
}

std::pair<std::string, NodeInfo> NodeDynamicDetect::AddNodeInfo(const tensor::TensorPtr &tensor,
                                                                const std::string &value_idx) {
  MS_EXCEPTION_IF_NULL(tensor);
  NodeInfo node_info;
  auto auto_meta_data = tensor->auto_grad_meta_data();
  if (auto_meta_data == nullptr) {
    node_info.value = tensor;
    node_info.grad_type = TensorGradType::kConstant;
    return {value_idx, node_info};
  }
  node_info.grad_type = auto_meta_data->grad_type();
  node_info.op_index = auto_meta_data->op_index();
  if (node_info.grad_type == TensorGradType::kConstant || node_info.grad_type == TensorGradType::kParameter) {
    node_info.value = tensor;
  }
  return {value_idx, node_info};
}

bool GradNodeDynamicDetect::CheckGradNodeDynamic(const TopCellInfoPtr &top_cell, const DynamicDetectNodeInfoPtr &node,
                                                 size_t op_index) {
  MS_EXCEPTION_IF_NULL(top_cell);
  if (top_cell->use_dynamic_shape_process()) {
    return true;
  }
  if (top_cell->is_need_save_dynamic_detect_nodes()) {
    SaveDynamicDetectNodeInfoInFirstTime(top_cell, node, op_index);
    // The net is regarded as a static net by default in the first time.
    return false;
  }
  bool use_dynamic_shape_process = IsNodeDynamic(top_cell, node, op_index);
  if (use_dynamic_shape_process) {
    MS_LOG(INFO) << "Prim: " << node->op_prim->name() << op_index
                 << " set use_dynamic_shape_process: " << use_dynamic_shape_process;
    top_cell->set_use_dynamic_shape_process(use_dynamic_shape_process);
    (void)cell_id_with_dynamic_detect_nodes_.erase(top_cell->obj_id_with_grad_order());
  } else {
    top_cell->set_use_dynamic_shape_process(false);
  }
  return use_dynamic_shape_process;
}

void GradNodeDynamicDetect::BuildDynamicDetectGradNodeInput(
  const AnfNodePtr &node, const std::string &index, std::vector<std::pair<std::string, NodeInfo>> *detect_node_info) {
  MS_EXCEPTION_IF_NULL(node);
  NodeInfo node_info;
  if (node->isa<CNode>()) {
    auto cnode = node->cast<CNodePtr>();
    if (cnode_hash_with_op_index_.find(cnode->hash()) == cnode_hash_with_op_index_.end()) {
      MS_LOG(EXCEPTION) << "Cnode can not found in cnode_hash_with_op_index_!" << cnode->DebugString();
    }
    node_info.op_index = cnode_hash_with_op_index_[cnode->hash()];
    node_info.grad_type = TensorGradType::kOpOutput;
    (void)detect_node_info->emplace_back(index, node_info);
  } else if (node->isa<ValueNode>()) {
    const auto value = GetValueNode<ValuePtr>(node);
    BuildDynamicDetectNodeInput(value, detect_node_info, index);
  } else if (node->isa<Parameter>()) {
    auto param = node->cast<ParameterPtr>();
    if (param->has_default()) {
      node_info.grad_type = TensorGradType::kParameter;
      node_info.value = param->default_param();
    } else {
      node_info.grad_type = TensorGradType::kInput;
    }
    (void)detect_node_info->emplace_back(index, node_info);
  }
}
bool DynamicShapeStrategy::IsNeedDoUnknownShapeInfer(const TopCellInfoPtr &top_cell) const {
  if (top_cell->is_dynamic_structure()) {
    return false;
  }
  if (top_cell->is_unknown_shape()) {
    return true;
  }
  return false;
}

bool DynamicShapeStrategy::IsNeedCheckGradGraphDynamic(const TopCellInfoPtr &top_cell) const {
  if (!enable_unknown_shape() || top_cell->is_dynamic_structure() || !top_cell->is_unknown_shape()) {
    return false;
  }
  return true;
}

bool DynamicShapeStrategy::IsNeedChangeTopCellToUnknownShape(const TopCellInfoPtr &top_cell) const {
  if (!enable_unknown_shape() || top_cell->is_dynamic_structure()) {
    return false;
  }

  if (!top_cell->is_unknown_shape() && !top_cell->use_dynamic_shape_process()) {
    return false;
  }
  return true;
}

void TopCellUnknownShapeDetect::SetDynamicInput(const py::object &obj, const py::args &args) {
  const auto &obj_id = PyNativeAlgo::PyParser::GetIdByPyObj(obj);
  // After first step, set inputs no need work again. Because the top cell of first step is already unknown shape and
  // follow step will keep unknown shape always, special input_signature
  if (obj_with_by_inputs_.find(obj_id) != obj_with_by_inputs_.end()) {
    MS_LOG(DEBUG) << "Obj " << obj_id << " has done set inputs before";
    return;
  }
  auto &args_info = obj_id_args_info_by_set_inputs_[obj_id];
  auto v_id = PyNativeAlgo::PyParser::GetArgsIdAndValue(args);
  args_info.arg_id_vec = v_id.first;
  for (const auto &v : v_id.second) {
    args_info.arg_base_shape_vec.emplace_back(v->ToAbstract()->BuildShape());
  }
  TryChangeTopCellToUnknownShape(obj_id, args_info, false);
  (void)obj_with_by_inputs_.emplace(obj_id);
}

void TopCellUnknownShapeDetect::TryChangeTopCellToUnknownShape(const std::string &obj_id,
                                                               const CellArgsInfoForSetInputs &cur_args_info,
                                                               bool is_auto_detect) {
  const auto &grad_executor = PyNativeAlgo::Common::GetPyNativeExecutor()->grad_executor();
  if (is_auto_detect) {
    // From auto detect
    auto &top_cell_list = grad_executor->already_run_top_cell();
    // To do obj_id or obj_id_with_grad_order
    const auto &obj_id_with_grad_order = grad_executor->GetAlreadyRunCellId(obj_id);
    const auto it =
      std::find_if(top_cell_list.begin(), top_cell_list.end(), [&obj_id_with_grad_order](const auto &elem) {
        return elem.second != nullptr && elem.second->obj_id_with_grad_order() == obj_id_with_grad_order;
      });
    if (it != top_cell_list.end()) {
      // Pre top cell is already unknown shape, check current top cell can match it
      if (it->second->is_unknown_shape() &&
          CanFindMatchedUnknownShapeTopCell(it->second, cur_args_info.arg_base_shape_vec)) {
        MS_LOG(DEBUG) << "Pre top cell has already been unknown shape and can match current top cell";
        ChangeTopCellToUnknownShape(grad_executor->top_cell(), it->second->input_args_info()->input_arg_base_shape_vec);
        return;
      }
      // If not match before, compare shape and change current top cell do unknown shape
      if (SetTopCellUnknownShape(grad_executor->top_cell(), it->second, cur_args_info.arg_base_shape_vec)) {
        top_cell_list.erase(it);
        return;
      }
    } else {
      // Set inputs, first step top cell working here
      const auto item = obj_id_args_info_by_set_inputs_.find(grad_executor->top_cell()->input_args_info()->obj_id);
      if (item != obj_id_args_info_by_set_inputs_.end()) {
        const auto &input_args_info = grad_executor->top_cell()->input_args_info();
        UpdateUnknownShapeAbsCache(input_args_info->input_arg_id_vec, input_args_info->input_arg_value_vec,
                                   item->second.arg_base_shape_vec);
        obj_id_args_info_by_set_inputs_.erase(item);
        return;
      }
      // C1.set_inputs, run C1(x); C2 is top cell, and run C2(x).
      if (std::any_of(cur_args_info.arg_base_shape_vec.begin(), cur_args_info.arg_base_shape_vec.end(),
                      [](const abstract::BaseShapePtr &base_shape) { return base_shape->IsDynamic(); })) {
        MS_LOG(DEBUG) << "Top cell is unknown shape now";
        grad_executor->top_cell()->set_is_unknown_shape(true);
      }
    }
  } else {
    // From set inputs. Has not create top cell yet
    if (grad_executor->TopCellHasNotBeenCreate()) {
      return;
    }
    // Jit, top cell create first, then set inputs run
    const auto item = obj_id_args_info_by_set_inputs_.find(grad_executor->top_cell()->input_args_info()->obj_id);
    if (item != obj_id_args_info_by_set_inputs_.end()) {
      MS_LOG(DEBUG) << "Get jit set inputs";
      ChangeTopCellToUnknownShape(grad_executor->top_cell(), cur_args_info.arg_base_shape_vec);
      obj_id_args_info_by_set_inputs_.erase(item);
    }
  }
}

void TopCellUnknownShapeDetect::UpdateUnknownShapeAbsCache(const std::vector<string> &input_arg_id_vec,
                                                           const std::vector<ValuePtr> &input_arg_value_vec,
                                                           const std::vector<abstract::BaseShapePtr> &args_base_shape) {
  for (size_t i = 0; i < args_base_shape.size(); i++) {
    MS_EXCEPTION_IF_NULL(args_base_shape[i]);
    MS_EXCEPTION_IF_NULL(input_arg_value_vec[i]);
    if (args_base_shape[i]->IsDynamic()) {
      if (args_base_shape[i]->isa<abstract::Shape>()) {
        grad_infer_operation_->UpdateAbsCache(input_arg_id_vec[i], input_arg_value_vec[i], args_base_shape[i], nullptr,
                                              i);
      } else if (args_base_shape[i]->isa<abstract::SequenceShape>()) {
        // Input arg is list or tuple
        const auto &seq_shape = args_base_shape[i]->cast<abstract::SequenceShapePtr>();
        const auto &seq_v = input_arg_value_vec[i]->cast<ValueSequencePtr>();
        if (seq_v->size() != seq_shape->size()) {
          MS_LOG(EXCEPTION) << "Sequence value size " << seq_v->size() << " is not equal to seq shape size "
                            << seq_shape->size();
        }
        MS_EXCEPTION_IF_NULL(seq_v);
        std::vector<std::string> id_vec;
        PyNativeAlgo::Common::SplitString(input_arg_id_vec[i], &id_vec);
        if (id_vec.size() != seq_shape->size()) {
          MS_LOG(EXCEPTION) << "Id size " << id_vec.size() << " is not equal to seq shape size " << seq_shape->size();
        }
        for (size_t j = 0; j < seq_shape->size(); ++j) {
          grad_infer_operation_->UpdateAbsCache(id_vec[j], seq_v->value()[j], seq_shape->shape()[j], nullptr, i + j);
        }
      }
    }
  }
}

void TopCellUnknownShapeDetect::UpdateArgsAbsToUnknownShapeAbs(const py::object &obj, const py::args &args) {
  if (obj_id_args_info_by_set_inputs_.empty()) {
    return;
  }

  const auto &grad_executor = PyNativeAlgo::Common::GetPyNativeExecutor()->grad_executor();
  bool top_cell_has_not_been_create = grad_executor->TopCellHasNotBeenCreate();
  // Top cell is already unknown shape
  if (!top_cell_has_not_been_create && grad_executor->top_cell()->is_unknown_shape()) {
    return;
  }

  // Current cell is has no set_inputs
  const auto &obj_id = PyNativeAlgo::PyParser::GetIdByPyObj(obj);
  const auto it = obj_id_args_info_by_set_inputs_.find(obj_id);
  if (it == obj_id_args_info_by_set_inputs_.end()) {
    return;
  }

  // Common cell args id and value not create in ParsePyArgsToInputArgsInfo, need get them now.
  // Update current cell id cache which maybe used for top cell
  const auto &args_id_v = PyNativeAlgo::PyParser::GetArgsIdAndValue(args);
  UpdateUnknownShapeAbsCache(args_id_v.first, args_id_v.second, it->second.arg_base_shape_vec);

  // C1.set_inputs, run C1(x); C2 is top cell, and run C2(x).
  if (top_cell_has_not_been_create) {
    // Has not create top cell yet
    obj_id_args_info_by_set_inputs_.erase(it);
    return;
  }

  // C1 is top cell, run C1(x); C2 set_inputs, and run C2(x).
  UpdatePossibleTopCellToUnknownShape(grad_executor->top_cell(), args_id_v.first, it->second.arg_base_shape_vec);
  obj_id_args_info_by_set_inputs_.erase(it);
}

void TopCellUnknownShapeDetect::UpdatePossibleTopCellToUnknownShape(const TopCellInfoPtr &cur_top_cell,
                                                                    const std::vector<string> &cur_arg_id_vec,
                                                                    const abstract::BaseShapePtrList &cur_args_shape) {
  MS_LOG(DEBUG) << "Update possible top cell";
  auto cur_top_cell_base_shape_vec = cur_top_cell->input_args_info()->input_arg_base_shape_vec;
  const auto &cur_top_cell_id_vec = cur_top_cell->input_args_info()->input_arg_id_vec;
  bool need_change_top_cell_info = false;
  // Check top cell args id is the same with current set inputs cell. If dynamic shape, update top cell to unknown shape
  for (size_t i = 0; i < cur_arg_id_vec.size(); ++i) {
    if (auto it = std::find(cur_top_cell_id_vec.begin(), cur_top_cell_id_vec.end(), cur_arg_id_vec[i]);
        it != cur_top_cell_id_vec.end() && cur_args_shape[i]->IsDynamic()) {
      auto id_index = it - cur_top_cell_id_vec.begin();
      cur_top_cell_base_shape_vec[id_index] = cur_args_shape[i];
      need_change_top_cell_info = true;
    }
  }
  // Change current top cell info
  if (need_change_top_cell_info) {
    cur_top_cell->ChangeTopCellInfo(cur_top_cell_base_shape_vec);
  }
}

bool TopCellUnknownShapeDetect::CanFindMatchedUnknownShapeTopCell(const TopCellInfoPtr &pre_top_cell,
                                                                  const abstract::BaseShapePtrList &cur_args_shape) {
  for (size_t i = 0; i < cur_args_shape.size(); ++i) {
    const auto &cur_shape = cur_args_shape[i];
    const auto &pre_top_cell_shape = pre_top_cell->input_args_info()->input_arg_base_shape_vec[i];
    MS_EXCEPTION_IF_NULL(cur_shape);
    MS_EXCEPTION_IF_NULL(pre_top_cell_shape);
    if (cur_shape->isa<abstract::Shape>() && pre_top_cell_shape->isa<abstract::Shape>()) {
      if (!IsMatch(cur_shape->cast<abstract::ShapePtr>()->shape(),
                   pre_top_cell_shape->cast<abstract::ShapePtr>()->shape())) {
        return false;
      }
    } else if (cur_shape->isa<abstract::SequenceShape>() && pre_top_cell_shape->isa<abstract::SequenceShape>()) {
      // Input arg is list or tuple
      const auto &cur_shape_seq = cur_shape->cast<abstract::SequenceShapePtr>();
      const auto &top_cell_shape_seq = pre_top_cell_shape->cast<abstract::SequenceShapePtr>();
      size_t cur_shape_size = cur_shape_seq->size();
      if (cur_shape_size != top_cell_shape_seq->size()) {
        MS_LOG(DEBUG) << "The " << i << "th args shape size is not the same, cur is " << cur_shape_seq->size()
                      << " and the elem is " << top_cell_shape_seq->size();
        return false;
      }
      for (size_t j = 0; j < cur_shape_size; ++j) {
        MS_EXCEPTION_IF_NULL(cur_shape_seq->shape()[j]);
        MS_EXCEPTION_IF_NULL(top_cell_shape_seq->shape()[j]);
        if (!IsMatch(cur_shape_seq->shape()[j]->cast<abstract::ShapePtr>()->shape(),
                     top_cell_shape_seq->shape()[j]->cast<abstract::ShapePtr>()->shape())) {
          return false;
        }
      }
    }
  }
  return true;
}

void TopCellUnknownShapeDetect::ChangeTopCellToUnknownShape(const TopCellInfoPtr &top_cell,
                                                            const abstract::BaseShapePtrList &args_unknown_shape) {
  if (top_cell->input_args_info()->input_arg_base_shape_vec.size() != args_unknown_shape.size()) {
    MS_LOG(EXCEPTION) << "Top cell args base shape size "
                      << top_cell->input_args_info()->input_arg_base_shape_vec.size()
                      << " is not equal to update unknown shape size " << args_unknown_shape.size();
  }
  UpdateUnknownShapeAbsCache(top_cell->input_args_info()->input_arg_id_vec,
                             top_cell->input_args_info()->input_arg_value_vec, args_unknown_shape);
  top_cell->ChangeTopCellInfo(args_unknown_shape);
}

bool TopCellUnknownShapeDetect::SetTopCellUnknownShape(const TopCellInfoPtr &cur_top_cell,
                                                       const TopCellInfoPtr &pre_top_cell,
                                                       const abstract::BaseShapePtrList &args_shape) {
  abstract::BaseShapePtrList args_unknown_shape;
  args_unknown_shape.reserve(args_shape.size());
  for (size_t i = 0; i < args_shape.size(); ++i) {
    const auto &cur_shape = args_shape[i];
    const auto &pre_top_cell_shape = pre_top_cell->input_args_info()->input_arg_base_shape_vec[i];
    MS_EXCEPTION_IF_NULL(cur_shape);
    MS_EXCEPTION_IF_NULL(pre_top_cell_shape);
    if (cur_shape->isa<abstract::Shape>() && pre_top_cell_shape->isa<abstract::Shape>()) {
      ShapeVector new_shape;
      auto has_unknown = GetUnknownShape(cur_shape->cast<abstract::ShapePtr>()->shape(),
                                         pre_top_cell_shape->cast<abstract::ShapePtr>()->shape(), &new_shape);
      if (has_unknown) {
        args_unknown_shape.emplace_back(std::make_shared<abstract::Shape>(new_shape));
      }
    } else if (cur_shape->isa<abstract::SequenceShape>() && pre_top_cell_shape->isa<abstract::SequenceShape>()) {
      // Input arg is list or tuple
      const auto &cur_shape_seq = cur_shape->cast<abstract::SequenceShapePtr>();
      const auto &pre_top_cell_shape_seq = pre_top_cell_shape->cast<abstract::SequenceShapePtr>();
      size_t cur_shape_size = cur_shape_seq->size();
      if (cur_shape_size != pre_top_cell_shape_seq->size()) {
        MS_LOG(DEBUG) << "The " << i << "th args shape size is not the same, cur is " << cur_shape_seq->size()
                      << " and the elem is " << pre_top_cell_shape_seq->size();
      }
      abstract::BaseShapePtrList shape_ptr_list;
      for (size_t j = 0; j < cur_shape_size; ++j) {
        const auto &cur_shape_elem = cur_shape_seq->shape()[j]->cast<abstract::ShapePtr>();
        MS_EXCEPTION_IF_NULL(cur_shape_seq);
        const auto &pre_top_cell_shape_elem = pre_top_cell_shape_seq->shape()[j]->cast<abstract::ShapePtr>();
        MS_EXCEPTION_IF_NULL(pre_top_cell_shape_elem);
        ShapeVector new_shape;
        auto has_unknown = GetUnknownShape(cur_shape_elem->shape(), pre_top_cell_shape_elem->shape(), &new_shape);
        if (has_unknown) {
          shape_ptr_list.emplace_back(std::make_shared<abstract::Shape>(new_shape));
        }
      }
      if (shape_ptr_list.size() == cur_shape_size) {
        args_unknown_shape.emplace_back(std::make_shared<abstract::TupleShape>(shape_ptr_list));
      }
    } else {
      MS_LOG(DEBUG) << "The " << i << "th args shape type is not the same, cur is " << cur_shape->ToString()
                    << " and the elem is " << pre_top_cell_shape->ToString();
      return false;
    }
  }
  if (args_unknown_shape.size() == args_shape.size()) {
    ChangeTopCellToUnknownShape(cur_top_cell, args_unknown_shape);
    return true;
  }
  return false;
}

DynamicDetectNodeInfoPtr GradNodeDynamicDetect::TransformDynamicDetectNode(const AnfNodePtr &node, size_t node_idx) {
  MS_EXCEPTION_IF_NULL(node);
  auto node_info = std::make_shared<DynamicDetectNodeInfo>();
  auto prim = GetCNodePrimitive(node);
  cnode_hash_with_op_index_[node->hash()] = node_idx;
  if (prim != nullptr) {
    node_info->op_prim = prim;
  }
  if (node->isa<CNode>()) {
    auto cnode = node->cast<CNodePtr>();
    for (size_t i = 1; i < cnode->size(); ++i) {
      const auto &input = cnode->input(i);
      (void)node_info->input_abs.emplace_back(input->abstract());
      BuildDynamicDetectGradNodeInput(input, std::to_string(i - 1), &node_info->inputs);
    }
  } else if (node->isa<ValueNode>() || node->isa<Parameter>()) {
    BuildDynamicDetectGradNodeInput(node, "", &node_info->inputs);
  }
  node_info->out_abs = node->abstract();
  return node_info;
}

std::pair<std::string, NodeInfo> GradNodeDynamicDetect::AddNodeInfo(const tensor::TensorPtr &tensor,
                                                                    const std::string &value_idx) {
  MS_EXCEPTION_IF_NULL(tensor);
  NodeInfo node_info;
  auto auto_meta_data = tensor->auto_grad_meta_data();
  if (auto_meta_data == nullptr) {
    node_info.value = tensor;
    node_info.grad_type = TensorGradType::kConstant;
    return {value_idx, node_info};
  }
  node_info.grad_type = auto_meta_data->grad_type();
  // Save op output tensor for replacing.
  node_info.value = tensor;
  return {value_idx, node_info};
}

bool GradNodeDynamicDetect::ProcessTensorInfo(const NodeInfo &old_node_info, const NodeInfo &new_node_info) {
  if (new_node_info.value == nullptr && old_node_info.value == nullptr) {
    return false;
  }
  if (new_node_info.value == nullptr || old_node_info.value == nullptr) {
    PrintCompareNodeInfo(new_node_info, old_node_info);
    return true;
  }
  if (new_node_info.grad_type == TensorGradType::kConstant && old_node_info.grad_type == TensorGradType::kConstant) {
    if (IsValuePtrEqual(new_node_info.value, old_node_info.value)) {
      return false;
    }
    auto new_tensor = new_node_info.value->cast<tensor::TensorPtr>();
    auto old_tensor = old_node_info.value->cast<tensor::TensorPtr>();
    if (new_tensor == nullptr || old_tensor == nullptr) {
      PrintCompareNodeInfo(new_node_info, old_node_info);
      return true;
    }
    // For tensor which has not device address, we need update tensor
    // To do
    if (new_tensor->device_address() == nullptr) {
      PrintCompareNodeInfo(new_node_info, old_node_info);
      MS_LOG(DEBUG) << "new tensor device addres is nullptr";
    }
    UpdatePreTensorInfo(new_tensor, old_tensor);
    return false;
  }
  if (new_node_info.grad_type == TensorGradType::kOpOutput && old_node_info.grad_type == TensorGradType::kOpOutput) {
    auto new_tensor = new_node_info.value->cast<tensor::TensorPtr>();
    MS_EXCEPTION_IF_NULL(new_tensor);
    auto old_tensor = old_node_info.value->cast<tensor::TensorPtr>();
    MS_EXCEPTION_IF_NULL(old_tensor);
    UpdatePreTensorInfo(new_tensor, old_tensor);
    return false;
  }
  PrintCompareNodeInfo(new_node_info, old_node_info);
  return true;
}

py::object DynamicShape::GetDynamicInput(const py::object &actual_input) {
  if (py::isinstance<py::tuple>(actual_input)) {
    auto tuple_actual_args = py::cast<py::tuple>(actual_input);
    size_t args_size = tuple_actual_args.size();
    py::tuple dyn_shape_args = py::tuple(args_size);
    for (size_t i = 0; i < args_size; ++i) {
      dyn_shape_args[i] = GetDynamicInput(tuple_actual_args[i]);
    }
    return dyn_shape_args;
  } else if (py::isinstance<py::list>(actual_input)) {
    auto list_actual_args = py::cast<py::list>(actual_input);
    size_t args_size = list_actual_args.size();
    py::list dyn_shape_args;
    for (size_t i = 0; i < args_size; ++i) {
      dyn_shape_args.append(GetDynamicInput(list_actual_args[i]));
    }
    return dyn_shape_args;
  } else if (py::isinstance<tensor::Tensor>(actual_input)) {
    const auto &infer = PyNativeAlgo::Common::GetPyNativeExecutor()->forward_executor()->infer_operation();
    auto tensor_ptr = py::cast<tensor::TensorPtr>(actual_input);
    MS_EXCEPTION_IF_NULL(tensor_ptr);
    auto dyn_compile_tensor = std::make_shared<tensor::Tensor>(tensor_ptr->data_type(), tensor_ptr->shape_c());
    const auto &abs = infer->GetNodeAbsById(PyNativeAlgo::PyParser::GetIdByPyObj(actual_input));
    if (abs != nullptr) {
      auto base_shape = abs->BuildShape()->cast<abstract::BaseShapePtr>();
      MS_EXCEPTION_IF_NULL(base_shape);
      if (base_shape->IsDynamic()) {
        dyn_compile_tensor->set_base_shape(base_shape);
      }
    }
    return PyNativeAlgo::DataConvert::ValueToPyObj(dyn_compile_tensor);
  }
  return actual_input;
}

void DynamicShape::SaveUnknownShapeAbsFromJit(const ValuePtr &v, const AbstractBasePtr &abs, size_t index) {
  MS_EXCEPTION_IF_NULL(v);
  MS_EXCEPTION_IF_NULL(abs);
  if (v->isa<ValueSequence>() && abs->isa<abstract::AbstractSequence>()) {
    const auto &v_seq = v->cast<ValueSequencePtr>();
    const auto &abs_seq = abs->cast<abstract::AbstractSequencePtr>();
    if (v_seq->size() != abs_seq->size()) {
      MS_LOG(EXCEPTION) << "Obj tuple size " << v_seq->size() << ", but abstract tuple size " << abs_seq->size();
    }
    for (size_t i = 0; i < v_seq->size(); ++i) {
      SaveUnknownShapeAbsFromJit(v_seq->value()[i], abs_seq->elements()[i], index);
    }
  } else if (v->isa<tensor::Tensor>() && abs->isa<abstract::AbstractTensor>()) {
    if (abs->BuildShape()->IsDynamic()) {
      top_cell_dynamic_detect_ptr_->grad_infer_operation()->UpdateAbsCache(PyNativeAlgo::Common::GetIdByValue(v), v,
                                                                           nullptr, abs, ++index);
    }
  } else {
    MS_LOG(EXCEPTION) << "Not match: obj " << v->ToString() << " and abs " << abs->ToString();
  }
}

bool DynamicShape::CheckGradGraphDynamic(const TopCellInfoPtr &top_cell, const FuncGraphPtr &grad_graph) {
  MS_EXCEPTION_IF_NULL(top_cell);
  MS_EXCEPTION_IF_NULL(grad_graph);
  const auto &root = grad_graph->get_return();
  MS_EXCEPTION_IF_NULL(root);
  auto seen = NewSeenGeneration();
  std::vector<AnfNodePtr> todo_nodes;
  (void)todo_nodes.emplace_back(root);
  size_t node_idx = 0;
  while (!todo_nodes.empty()) {
    auto &node = todo_nodes.back();
    if (node->extra_seen_ == seen) {
      todo_nodes.pop_back();
      continue;
    }
    if (node->seen_ == seen) {
      if (grad_node_dynamic_detect_ptr_->CheckGradNodeDynamic(
            top_cell, grad_node_dynamic_detect_ptr_->TransformDynamicDetectNode(node, node_idx), node_idx)) {
        return true;
      }
      node->extra_seen_ = seen;
      todo_nodes.pop_back();
      ++node_idx;
      continue;
    }
    node->seen_ = seen;
    for (auto &next : SuccDeeperCNode(node)) {
      if (next == nullptr || next->extra_seen_ == seen) {
        continue;
      }
      if (next->seen_ != seen) {
        (void)todo_nodes.emplace_back(std::move(next));
        continue;
      }
      auto fg = next->func_graph();
      if (fg != nullptr && fg->return_node() == next) {
        continue;
      }
      MS_LOG(EXCEPTION) << "Graph cycle exists, strike node: " << next->DebugString();
    }
  }
  return false;
}

bool DynamicOptimization::IsCnodeInputsDynamic(const CNodePtr &old_parent_node, const CNodePtr &new_parent_node,
                                               size_t node_index,
                                               const std::vector<int32_t> &old_op_index_of_cnode_inputs) {
  const auto &old_anf_inputs = old_parent_node->inputs();
  const auto &new_anf_inputs = new_parent_node->inputs();
  if (old_anf_inputs.size() != new_anf_inputs.size()) {
    MS_LOG(DEBUG) << "Graph is dynamic, old input size: " << old_anf_inputs.size()
                  << " new input_infos: " << new_anf_inputs.size();
    return true;
  }
  for (size_t i = 1; i < new_anf_inputs.size(); i++) {
    const auto &new_anf_input = new_anf_inputs[i];
    MS_EXCEPTION_IF_NULL(new_anf_input);
    const auto &old_anf_input = old_anf_inputs[i];
    MS_EXCEPTION_IF_NULL(old_anf_input);

    if (new_anf_input->isa<ValueNode>()) {
      if (old_anf_input->isa<Parameter>()) {
        MS_LOG(DEBUG) << "The " << i << "th input is variable, cur input is a value, old input is a parameter."
                      << old_anf_input->DebugString();
        auto parameter = old_anf_input->cast<ParameterPtr>();
        (void)index_of_parameters_.emplace_back(
          std::make_pair(std::make_pair(new_parent_node, i), old_anf_input->abstract()));
        if (is_need_replace_data_) {
          parameter->set_default_param(GetValueNode(new_anf_input));
        }
        continue;
      }
      auto old_value = GetValueNode(old_anf_input);
      auto new_value = GetValueNode(new_anf_input);
      MS_EXCEPTION_IF_NULL(old_value);
      MS_EXCEPTION_IF_NULL(new_value);
      if (old_value->isa<tensor::Tensor>() && new_value->isa<tensor::Tensor>()) {
        auto old_tensor = old_value->cast<tensor::TensorPtr>();
        auto new_tensor = new_value->cast<tensor::TensorPtr>();
        if (old_tensor->is_forward_output() && new_tensor->is_forward_output()) {
          (void)CompareAndUpdateAbs(old_anf_input->abstract(), new_anf_input->abstract(), true);
          if (is_need_replace_data_) {
            UpdatePreTensorInfo(old_tensor, new_tensor);
          }
          continue;
        } else if (old_tensor->is_forward_output() || new_tensor->is_forward_output()) {
          MS_LOG(DEBUG) << "Old tensor is forward output: " << "new tensor is forward output: " << new_tensor->is_forward_output();
          return true;
        }
      }
      if (!IsValuePtrEqual(old_value, new_value)) {
        auto param = analyzed_grad_graph_->add_parameter();
        (void)CompareAndUpdateAbs(old_anf_input->abstract(), new_anf_input->abstract(), true);
        param->set_abstract(old_anf_input->abstract());
        old_parent_node->set_input(i, param);
        MS_LOG(DEBUG) << "The " << i << "th input, value is different." << "old value: "
                      << old_value->ToString() << "new value" << new_value->ToString();
        return true;
      }
    } else if (new_anf_input->isa<CNode>()) {
      // Compare cnode abstract.
      if (!old_anf_input->isa<CNode>()) {
        MS_LOG(DEBUG) << "The " << i << "th input is different, cur input is a cnode, old input is not a cnode.";
        return true;
      }

      if (CompareAndUpdateAbs(old_anf_input->abstract(), new_anf_input->abstract(), true)) {
        MS_LOG(DEBUG) << "The " << i << "th input, abs is different.";
        return true;
      }

      if (i >= old_op_index_of_cnode_inputs.size()) {
        MS_LOG(EXCEPTION) << "i - 1 is out of range, i - 1:" << i
                          << " old_op_index_of_cnode_inputs.size:" << old_op_index_of_cnode_inputs.size();
      }

      // Compare cnode edge.
      auto old_op_index = old_op_index_of_cnode_inputs[i];
      if (cnode_hash_with_op_index_.count(new_anf_input->hash()) == 0) {
        MS_LOG(EXCEPTION) << "Can not find new_anf_input op index" << new_anf_input->DebugString();
      }
      auto new_op_index = cnode_hash_with_op_index_.at(new_anf_input->hash());
      if (old_op_index != new_op_index) {
        MS_LOG(DEBUG) << "The " << i << "th input, op_index is different, old op_index: " << old_op_index
                      << " new op_index: " << node_index;
        return true;
      }
    } else {
      // Compare parameter.
      if (!new_anf_input->isa<Parameter>()) {
        MS_LOG(EXCEPTION) << "new_anf_input: " << new_anf_input->fullname_with_scope()
                          << " is none of value node, cnode and parameter.";
      }

      if (!IsParamInfoEqual(new_anf_input, old_anf_input)) {
        MS_LOG(DEBUG) << "The " << i << "th input, param info is different.";
        return true;
      }
      if (CompareAndUpdateAbs(new_anf_input->abstract(), new_anf_input->abstract(), true)) {
        MS_LOG(DEBUG) << "The " << i << "th input, param abs is different";
        return true;
      }
    }
  }
  return false;
}

bool DynamicOptimization::IsDynamicDetectCnodeChange(
  const DynamicNodeUniquePtr &old_node_info, const CNodePtr &new_cnode, size_t node_index,
  const mindspore::HashMap<size_t, int32_t> &cnode_hash_with_op_index) {
  MS_EXCEPTION_IF_NULL(old_node_info);
  MS_EXCEPTION_IF_NULL(new_cnode);
  auto old_anf_node = old_node_info->anf_node;
  if (!old_anf_node->isa<CNode>()) {
    MS_LOG(DEBUG) << "Graph is dynamic, new node is a cnode, old node is not a cnode";
    return true;
  }

  auto old_cnode = old_anf_node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(old_cnode);

  // 2.Detect cnode prim
  auto old_prim = GetCNodePrimitive(old_cnode);
  auto new_prim = GetCNodePrimitive(new_cnode);
  if (!common::IsEqual(old_prim, new_prim)) {
    MS_LOG(DEBUG) << "Graph is dynamic, old prim: " << (old_prim == nullptr ? "nullptr" : old_prim->name())
                  << " new prim: " << (new_prim == nullptr ? "nullptr" : new_prim->name())
                  << ", old attr:" << (old_prim == nullptr ? "nullptr" : old_prim->GetAttrsText())
                  << ", new attr:" << (new_prim == nullptr ? "nullptr" : new_prim->GetAttrsText());
    return true;
  }

  // 3.Detect output abs
  if (CompareAndUpdateAbs(old_cnode->abstract(), new_cnode->abstract(), true)) {
    MS_LOG(DEBUG) << "Graph is dynamic, output_abs is different";
    return true;
  }
  lazy_update_abstract_.emplace_back(new_cnode, old_cnode->abstract());
  // 4.Detect inputs
  return IsCnodeInputsDynamic(old_cnode, new_cnode, node_index, old_node_info->op_index_of_node);
}

bool DynamicOptimization::IsNeedSaveDynamicNodes(const std::string &obj_id_with_grad_order) {
  if (obj_id_with_dynamic_nodes_.find(obj_id_with_grad_order) == obj_id_with_dynamic_nodes_.end()) {
    return true;
  }
  return false;
}

void DynamicOptimization::SaveDynamicNodeInfoInFirstTime(const std::string &obj_id_with_grad_order,
                                                         const AnfNodePtr &anf_node) {
  std::vector<int32_t> op_index;
  if (anf_node->isa<CNode>()) {
    auto cnode = anf_node->cast<CNodePtr>();
    op_index.resize(cnode->size(), -1);
    for (size_t i = 1; i < cnode->size(); ++i) {
      const auto &input = cnode->input(i);
      size_t input_hash = input->hash();
      if (cnode_hash_with_op_index_.find(input_hash) != cnode_hash_with_op_index_.end()) {
        op_index[i] = cnode_hash_with_op_index_[input_hash];
      }
    }
  }
  (void)obj_id_with_dynamic_nodes_[obj_id_with_grad_order].emplace_back(
    std::make_unique<DynamicNode>(anf_node, op_index));
}
bool DynamicOptimization::IsGradNodeDynamic(const TopCellInfoPtr &top_cell, const AnfNodePtr &anf_node,
                                            size_t node_idx) {
  MS_EXCEPTION_IF_NULL(anf_node);
  if (anf_node->isa<CNode>()) {
    cnode_hash_with_op_index_[anf_node->hash()] = node_idx;
  }
  if (top_cell->is_need_save_dynamic_detect_nodes()) {
    SaveDynamicNodeInfoInFirstTime(top_cell->obj_id_with_grad_order(), anf_node);
    // The net is regarded as a static net by default in the first time.
    return false;
  }

  MS_LOG(DEBUG) << "Check node " << anf_node->DebugString() << " node_idx: " << node_idx
                << " obj_id_with_grad_order:" << top_cell->obj_id_with_grad_order()
                << ", cell id:" << top_cell->cell_id();
  auto &dynamic_nodes = obj_id_with_dynamic_nodes_[top_cell->obj_id_with_grad_order()];
  if (node_idx >= dynamic_nodes.size()) {
    MS_LOG(DEBUG) << "Old dynamic_nodes size: " << dynamic_nodes.size() << ", cur node_idx is: " << node_idx
                  << ", graph is dynamic.";
    return true;
  }

  // 1.Detect ms_function phase
  const auto &old_node_info = dynamic_nodes[node_idx];

  const auto &old_anf_node = old_node_info->anf_node;
  MS_EXCEPTION_IF_NULL(old_anf_node);
  if (anf_node->isa<CNode>()) {
    auto cnode = anf_node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(cnode);
    if (IsDynamicDetectCnodeChange(old_node_info, cnode, node_idx, cnode_hash_with_op_index_)) {
      MS_LOG(DEBUG) << "Graph is dynamic, node_idx: " << node_idx
                    << " is different, cnode: " << cnode->fullname_with_scope();
      return true;
    }
  } else if (anf_node->isa<ValueNode>()) {
    if (!old_anf_node->isa<ValueNode>()) {
      MS_LOG(DEBUG) << "Graph is dynamic, new node: " << anf_node->fullname_with_scope() << " is a value node,"
                    << " old node: " << old_anf_node->fullname_with_scope() << " is not a value node.";
      return true;
    }

    if (!IsValuePtrEqual(GetValueNode(old_anf_node), GetValueNode(anf_node))) {
      MS_LOG(DEBUG) << "Graph is dynamic, new node: " << anf_node->fullname_with_scope()
                    << " old node: " << old_anf_node->fullname_with_scope() << " value is different.";
      return true;
    }
  } else {
    if (!anf_node->isa<Parameter>()) {
      MS_LOG(EXCEPTION) << "anf_node: " << anf_node->fullname_with_scope()
                        << " is none of value node, cnode and parameter.";
    }

    if (!IsParamInfoEqual(anf_node, old_anf_node)) {
      MS_LOG(DEBUG) << "Graph is dynamic, new node: " << anf_node->fullname_with_scope()
                    << " old node: " << old_anf_node->fullname_with_scope() << " is different.";
      return true;
    }
  }
  return false;
}

bool DynamicOptimization::CheckGradGraphDynamic(const TopCellInfoPtr &top_cell, const FuncGraphPtr &grad_graph) {
  MS_EXCEPTION_IF_NULL(top_cell);
  MS_EXCEPTION_IF_NULL(grad_graph);
  const auto &root = grad_graph->get_return();
  MS_EXCEPTION_IF_NULL(root);
  auto seen = NewSeenGeneration();
  std::vector<AnfNodePtr> todo_nodes;
  (void)todo_nodes.emplace_back(root);
  size_t node_idx = 0;
  bool is_need_save_dynamic_nodes = IsNeedSaveDynamicNodes(top_cell->obj_id_with_grad_order());
  top_cell->set_need_save_dynamic_detect_nodes(is_need_save_dynamic_nodes);
  if (is_need_save_dynamic_nodes) {
    analyzed_grad_graph_ = grad_graph;
  }
  bool is_dynamic_structure = false;
  while (!todo_nodes.empty()) {
    auto &node = todo_nodes.back();
    if (node->extra_seen_ == seen) {
      todo_nodes.pop_back();
      continue;
    }
    if (node->seen_ == seen) {
      if (IsGradNodeDynamic(top_cell, node, node_idx)) {
        is_dynamic_structure = true;
      }
      node->extra_seen_ = seen;
      todo_nodes.pop_back();
      ++node_idx;
      continue;
    }
    node->seen_ = seen;
    for (auto &next : SuccDeeperCNode(node)) {
      if (next == nullptr || next->extra_seen_ == seen) {
        continue;
      }
      if (next->seen_ != seen) {
        (void)todo_nodes.emplace_back(std::move(next));
        continue;
      }
      auto fg = next->func_graph();
      if (fg != nullptr && fg->return_node() == next) {
        continue;
      }
      MS_LOG(EXCEPTION) << "Graph cycle exists, strike node: " << next->DebugString();
    }

  }
  cnode_hash_with_op_index_.clear();
  index_of_parameters_.clear();
  return false;
}

bool DynamicShapeParser::ParseGradGraph(const TopCellInfoPtr &top_cell, const FuncGraphPtr &grad_graph) {
  bool is_dynamic_structure = CheckGradGraphDynamic(top_cell, grad_graph);
  if (is_dynamic_structure && is_graph_prepared_) {
    return false;
  }
  if (!is_dynamic_structure && is_graph_prepared_) {
    return true;
  }
  if (!is_dynamic_structure) {
    counter_++;
  } else {
    counter_ = 0;
  }
  if (counter_ > 10) {
    is_graph_prepared_ = true;
    dynamic_optimization_->set_need_replace_data(true);
    auto optimizated_graph = GetOptimizedGraph();
    top_cell->resource()->set_func_graph(optimizated_graph);
    (void)already_run_unknown_shape_cell_.insert({top_cell->obj_id_with_grad_order(), top_cell});
    return true;
  }
  return false;
}
}  // namespace pynative
}  // namespace mindspore
