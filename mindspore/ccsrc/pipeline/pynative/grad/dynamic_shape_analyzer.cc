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

#include "ir/anf.h"
#include "ir/func_graph_cloner.h"
#include "pipeline/pynative/pynative_utils.h"
#include "pipeline/pynative/grad/bprop_tensor_replace.h"
#include "dynamic_shape_analyzer.h"
namespace mindspore {
namespace pynative {
namespace {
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
bool CheckShapeEqual(const abstract::BaseShapePtr &old_base_shape, const abstract::BaseShapePtr &new_base_shape,
                     bool need_update_abs) {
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
}  // namespace

void CellInfo::ExecutePolicy(const GraphStatus &graph_status) {
  if (graph_status != GraphStatus::kStaticShape) {
    counter_ = 0;
    interval_ += 1;
  } else {
    counter_++;
  }
  if (interval_ > kMaxInterval && counter_ < kMaxCounter) {
    set_graphs_status(GraphStatus::kDynamicStructure);
    return;
  }
  if (counter_ > kMaxCounter) {
    set_can_compile_unknown_shape_graph(true);
  }
}

GraphStatus DynamicShapeDetector::IsCnodeInputsDynamic(const CNodePtr &old_parent_node, const CNodePtr &new_parent_node,
                                                       size_t node_index,
                                                       const std::vector<int32_t> &old_op_index_of_cnode_inputs,
                                                       std::vector<ValuePtr> *args) {
  const auto &old_anf_inputs = old_parent_node->inputs();
  const auto &new_anf_inputs = new_parent_node->inputs();
  if (old_anf_inputs.size() != new_anf_inputs.size()) {
    MS_LOG(DEBUG) << "Graph is dynamic, old input size: " << old_anf_inputs.size()
                  << " new input_infos: " << new_anf_inputs.size();
    return GraphStatus::kDynamicStructure;
  }
  for (size_t i = 1; i < new_anf_inputs.size(); i++) {
    const auto &new_anf_input = new_anf_inputs[i];
    MS_EXCEPTION_IF_NULL(new_anf_input);
    const auto &old_anf_input = old_anf_inputs[i];
    MS_EXCEPTION_IF_NULL(old_anf_input);
    GraphStatus ret = GraphStatus::kStaticShape;
    if (new_anf_input->isa<ValueNode>()) {
      ret = CheckValueNodeInputDynamic(old_parent_node, new_anf_input, old_anf_input, i, args);
    } else if (new_anf_input->isa<CNode>()) {
      ret = CheckCNodeInputDynamic(new_anf_input, old_anf_input, old_op_index_of_cnode_inputs, i);
    } else {
      ret = CheckParameterInputDynamic(new_anf_input, old_anf_input, i);
    }
    if (ret == GraphStatus::kDynamicStructure) {
      return ret;
    }
  }
  return GraphStatus::kStaticShape;
}

GraphStatus DynamicShapeDetector::IsDynamicDetectCnodeChange(const DynamicDetectNodeUniquePtr &old_node_info,
                                                             const CNodePtr &new_cnode, size_t node_index,
                                                             std::vector<ValuePtr> *args) {
  MS_EXCEPTION_IF_NULL(old_node_info);
  MS_EXCEPTION_IF_NULL(new_cnode);
  auto old_anf_node = old_node_info->anf_node;
  if (!old_anf_node->isa<CNode>()) {
    MS_LOG(DEBUG) << "Graph is dynamic, new node is a cnode, old node is not a cnode";
    return GraphStatus::kDynamicStructure;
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
    return GraphStatus::kDynamicStructure;
  }

  // 3.Detect output abs
  if (CompareAndUpdateAbs(old_cnode->abstract(), new_cnode->abstract(), !is_update_data_)) {
    MS_LOG(DEBUG) << "Graph is dynamic, output_abs is different";
    return GraphStatus::kDynamicShape;
  }
  // 4.Detect inputs
  return IsCnodeInputsDynamic(old_cnode, new_cnode, node_index, old_node_info->op_index_of_node, args);
}

void DynamicShapeDetector::SaveDynamicNodeInfoInFirstTime(const std::string &obj_id_with_grad_order,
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
    std::make_unique<DynamicDetectNode>(anf_node, op_index));
}

GraphStatus DynamicShapeDetector::IsGradNodeDynamic(const TopCellInfoPtr &top_cell, const AnfNodePtr &anf_node,
                                                    size_t node_idx, std::vector<ValuePtr> *args) {
  MS_EXCEPTION_IF_NULL(anf_node);
  if (anf_node->isa<CNode>()) {
    cnode_hash_with_op_index_[anf_node->hash()] = node_idx;
  }
  if (top_cell->is_need_save_dynamic_detect_grad_nodes()) {
    SaveDynamicNodeInfoInFirstTime(top_cell->obj_id_with_grad_order(), anf_node);
    // The net is regarded as a static net by default in the first time.
    return GraphStatus::kStaticShape;
  }

  MS_LOG(DEBUG) << "Check node " << anf_node->DebugString() << " node_idx: " << node_idx
                << " obj_id_with_grad_order:" << top_cell->obj_id_with_grad_order()
                << ", cell id:" << top_cell->cell_id();
  auto &dynamic_nodes = obj_id_with_dynamic_nodes_[top_cell->obj_id_with_grad_order()];
  if (node_idx >= dynamic_nodes.size()) {
    MS_LOG(DEBUG) << "Old dynamic_nodes size: " << dynamic_nodes.size() << ", cur node_idx is: " << node_idx
                  << ", graph is dynamic.";
    return GraphStatus::kDynamicStructure;
  }

  const auto &old_node_info = dynamic_nodes[node_idx];
  const auto &old_anf_node = old_node_info->anf_node;
  MS_EXCEPTION_IF_NULL(old_anf_node);

  if (optimized_graph_ == nullptr && is_update_data_) {
    UpdateArgsInfo(old_anf_node, anf_node, args);
  }
  if (anf_node->isa<CNode>()) {
    auto cnode = anf_node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(cnode);
    if (IsDynamicDetectCnodeChange(old_node_info, cnode, node_idx, args) == GraphStatus::kDynamicStructure) {
      MS_LOG(DEBUG) << "Graph is dynamic, node_idx: " << node_idx
                    << " is different, cnode: " << cnode->fullname_with_scope();
      return GraphStatus::kDynamicStructure;
    }
  } else if (anf_node->isa<ValueNode>()) {
    if (!old_anf_node->isa<ValueNode>()) {
      MS_LOG(DEBUG) << "Graph is dynamic, new node: " << anf_node->fullname_with_scope() << " is a value node,"
                    << " old node: " << old_anf_node->fullname_with_scope() << " is not a value node.";
      return GraphStatus::kDynamicStructure;
    }

    if (!IsValuePtrEqual(GetValueNode(old_anf_node), GetValueNode(anf_node))) {
      MS_LOG(DEBUG) << "Graph is dynamic, new node: " << anf_node->fullname_with_scope()
                    << " old node: " << old_anf_node->fullname_with_scope() << " value is different.";
      return GraphStatus::kDynamicStructure;
    }
  } else {
    if (!anf_node->isa<Parameter>()) {
      MS_LOG(EXCEPTION) << "anf_node: " << anf_node->fullname_with_scope()
                        << " is none of value node, cnode and parameter.";
    }

    if (!IsParamInfoEqual(anf_node, old_anf_node)) {
      MS_LOG(DEBUG) << "Graph is dynamic, new node: " << anf_node->fullname_with_scope()
                    << " old node: " << old_anf_node->fullname_with_scope() << " is different.";
      return GraphStatus::kDynamicStructure;
    }
  }
  return GraphStatus::kStaticShape;
}

GraphStatus DynamicShapeDetector::CheckGradGraphDynamic(const TopCellInfoPtr &top_cell, const FuncGraphPtr &grad_graph,
                                                        bool is_update_data, std::vector<ValuePtr> *args) {
  MS_EXCEPTION_IF_NULL(top_cell);
  MS_EXCEPTION_IF_NULL(grad_graph);
  set_is_update_data(is_update_data);
  const auto &root = grad_graph->get_return();
  MS_EXCEPTION_IF_NULL(root);
  auto seen = NewSeenGeneration();
  std::vector<AnfNodePtr> todo_nodes;
  (void)todo_nodes.emplace_back(root);
  size_t node_idx = 0;
  GraphStatus ret = GraphStatus::kStaticShape;
  while (!todo_nodes.empty()) {
    auto &node = todo_nodes.back();
    if (node->extra_seen_ == seen) {
      todo_nodes.pop_back();
      continue;
    }
    if (node->seen_ == seen) {
      GraphStatus cur_status = IsGradNodeDynamic(top_cell, node, node_idx, args);
      ret = (cur_status != GraphStatus::kStaticShape ? cur_status : ret);
      if (cur_status == GraphStatus::kDynamicStructure) {
        return ret;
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
  ClearResource();
  return ret;
}

GraphStatus DynamicShapeDetector::CheckValueNodeInputDynamic(const CNodePtr &old_parent_node,
                                                             const AnfNodePtr &new_anf_node,
                                                             const AnfNodePtr &old_anf_node, size_t index,
                                                             std::vector<ValuePtr> *args) {
  MS_EXCEPTION_IF_NULL(old_parent_node);
  MS_EXCEPTION_IF_NULL(new_anf_node);
  MS_EXCEPTION_IF_NULL(old_anf_node);
  if (old_anf_node->isa<Parameter>()) {
    if (is_update_data_) {
      if (parameter_index_[old_anf_node] >= args->size()) {
        MS_LOG(EXCEPTION) << "args size is: " << args->size()
                          << " parameter index is: " << parameter_index_[old_anf_node];
      }
      (*args)[parameter_index_[old_anf_node]] = GetValueNode(new_anf_node);
    }
    return GraphStatus::kStaticShape;
  }
  if (!old_anf_node->isa<ValueNode>()) {
    return GraphStatus::kDynamicStructure;
  }
  auto old_value = GetValueNode(old_anf_node);
  auto new_value = GetValueNode(new_anf_node);
  MS_EXCEPTION_IF_NULL(old_value);
  MS_EXCEPTION_IF_NULL(new_value);
  if (old_value->isa<tensor::Tensor>() && new_value->isa<tensor::Tensor>()) {
    auto old_tensor = old_value->cast<tensor::TensorPtr>();
    auto new_tensor = new_value->cast<tensor::TensorPtr>();
    if (old_tensor->is_forward_output() && new_tensor->is_forward_output()) {
      bool ret = CompareAndUpdateAbs(old_anf_node->abstract(), new_anf_node->abstract(), !is_update_data_);
      if (is_update_data_) {
        if (ret) {
          return GraphStatus::kDynamicStructure;
        }
        PyNativeAlgo::Common::UpdatePreTensorInfo(new_tensor, old_tensor);
      }
      return GraphStatus::kDynamicShape;
    } else if (old_tensor->is_forward_output() || new_tensor->is_forward_output()) {
      MS_LOG(DEBUG) << "Old tensor is forward output: "
                    << "new tensor is forward output: " << new_tensor->is_forward_output();
      return GraphStatus::kDynamicStructure;
    }
  }
  if (!IsValuePtrEqual(old_value, new_value)) {
    if (is_update_data_) {
      return GraphStatus::kDynamicStructure;
    }
    auto parent_func_graph = old_parent_node->func_graph();
    MS_EXCEPTION_IF_NULL(parent_func_graph);
    const auto &param = parent_func_graph->add_parameter();
    (void)CompareAndUpdateAbs(old_anf_node->abstract(), new_anf_node->abstract(), !is_update_data_);
    param->set_abstract(old_anf_node->abstract());
    old_parent_node->set_input(index, param);
    MS_LOG(DEBUG) << "The " << index << "th input, value is different."
                  << "old value: " << old_value->ToString() << "new value" << new_value->ToString();
    return GraphStatus::kDynamicShape;
  }
  return GraphStatus::kStaticShape;
}

GraphStatus DynamicShapeDetector::CheckCNodeInputDynamic(const AnfNodePtr &new_anf_node, const AnfNodePtr &old_anf_node,
                                                         const std::vector<int32_t> &old_op_index_of_cnode_inputs,
                                                         size_t index) {
  if (!old_anf_node->isa<CNode>()) {
    MS_LOG(DEBUG) << "The " << index << "th input is different, cur input is a cnode, old input is not a cnode.";
    return GraphStatus::kDynamicStructure;
  }

  if (index >= old_op_index_of_cnode_inputs.size()) {
    MS_LOG(EXCEPTION) << "i - 1 is out of range, i - 1:" << index
                      << " old_op_index_of_cnode_inputs.size:" << old_op_index_of_cnode_inputs.size();
  }
  // Compare cnode edge.
  auto old_op_index = old_op_index_of_cnode_inputs[index];
  if (cnode_hash_with_op_index_.count(new_anf_node->hash()) == 0) {
    MS_LOG(EXCEPTION) << "Can not find new_anf_input op index" << new_anf_node->DebugString();
  }
  auto new_op_index = cnode_hash_with_op_index_.at(new_anf_node->hash());
  if (old_op_index != new_op_index) {
    MS_LOG(DEBUG) << "The " << index << "th input, op_index is different, old op_index: " << old_op_index
                  << " new op_index: " << new_op_index;
    return GraphStatus::kDynamicStructure;
  }
  return GraphStatus::kStaticShape;
}

GraphStatus DynamicShapeDetector::CheckParameterInputDynamic(const AnfNodePtr &new_anf_node,
                                                             const AnfNodePtr &old_anf_node, size_t index) {
  if (!new_anf_node->isa<Parameter>()) {
    MS_LOG(EXCEPTION) << "new_anf_input: " << new_anf_node->fullname_with_scope()
                      << " is none of value node, cnode and parameter.";
  }
  if (!IsParamInfoEqual(new_anf_node, old_anf_node)) {
    MS_LOG(DEBUG) << "The " << index << "th input, param info is different.";
    return GraphStatus::kDynamicStructure;
  }
  if (CompareAndUpdateAbs(new_anf_node->abstract(), old_anf_node->abstract(), !is_update_data_)) {
    MS_LOG(DEBUG) << "The " << index << "th input, param abs is different";
    if (is_update_data_) {
      return GraphStatus::kDynamicStructure;
    }
  }
  return GraphStatus::kStaticShape;
}

void DynamicShapeDetector::UpdateArgsInfo(const AnfNodePtr &old_node, const AnfNodePtr &new_node,
                                          std::vector<ValuePtr> *args) {
  MS_EXCEPTION_IF_NULL(old_node);
  MS_EXCEPTION_IF_NULL(new_node);
  auto new_grad_graph = new_node->func_graph();
  auto old_grad_graph = old_node->func_graph();
  MS_EXCEPTION_IF_NULL(new_grad_graph);
  MS_EXCEPTION_IF_NULL(old_grad_graph);
  set_optimized_graph(old_grad_graph);
  size_t value_parameter_size = optimized_graph()->parameters().size() - new_grad_graph->parameters().size();
  args->resize(value_parameter_size);
  for (size_t i = 0; i < value_parameter_size; ++i) {
    size_t index = i + new_grad_graph->parameters().size();
    parameter_index_[optimized_graph()->parameters()[index]] = i;
  }
}

void DynamicShapeDetector::ClearResource() {
  cnode_hash_with_op_index_.clear();
  parameter_index_.clear();
  is_update_data_ = false;
  optimized_graph_ = nullptr;
}

AnalyzeDataPtr DynamicShapeAnalyzer::AnalyzeGraph(const TopCellInfoPtr &top_cell, const FuncGraphPtr &func_graph) {
  MS_EXCEPTION_IF_NULL(top_cell);
  MS_EXCEPTION_IF_NULL(func_graph);
  auto analysis_graph = func_graph;
  CellInfoPtr cell_info = nullptr;
  if (obj_id_with_grad_order_cell_info_.find(top_cell->obj_id_with_grad_order()) ==
      obj_id_with_grad_order_cell_info_.end()) {
    // If need save grad nodes, we need basically clone graph, because front graph is combined with backend graph, It
    // may change node. Second reason is that actor tensor store key is value node, because we need use same graph for
    // second compile, when first graph is destroyed, the tensor store will be corrupted.
    analysis_graph = BasicClone(func_graph, true);
    cell_info = std::make_shared<CellInfo>(analysis_graph);
    obj_id_with_grad_order_cell_info_.insert({top_cell->obj_id_with_grad_order(), cell_info});
    top_cell->set_need_save_dynamic_detect_grad_nodes(true);
  } else {
    cell_info = obj_id_with_grad_order_cell_info_.at(top_cell->obj_id_with_grad_order());
  }

  std::vector<ValuePtr> args;
  if (cell_info->graph_status() == GraphStatus::kDynamicStructure) {
    return std::make_shared<AnalyzeData>(nullptr, args, cell_info->graph_status(), false);
  }
  GraphStatus status = GraphStatus::kStaticShape;
  if (cell_info->has_construct_unknown_shape_graph()) {
    status = CheckAndUpdateGraph(top_cell, analysis_graph, true, &args);
    cell_info->set_graphs_status(status);
    MS_EXCEPTION_IF_NULL(cell_info->top_cell());
    return std::make_shared<AnalyzeData>(cell_info->top_cell(), args, status, false);
  } else if (cell_info->can_compile_unknown_shape_graph()) {
    status = CheckAndUpdateGraph(top_cell, analysis_graph, true, &args);
    cell_info->set_top_cell(top_cell);
    cell_info->set_graphs_status(status);
    return std::make_shared<AnalyzeData>(top_cell, args, status, true);
  } else {
    status = CheckAndUpdateGraph(top_cell, analysis_graph, false, &args);
    cell_info->set_graphs_status(status);
    cell_info->ExecutePolicy(status);
    return std::make_shared<AnalyzeData>(nullptr, args, status, true);
  }
}
GraphStatus DynamicShapeAnalyzer::CheckAndUpdateGraph(const TopCellInfoPtr &top_cell, const FuncGraphPtr &grad_graph,
                                                      bool is_update_data, std::vector<ValuePtr> *args) {
  auto status = dynamic_shape_detector_->CheckGradGraphDynamic(top_cell, grad_graph, is_update_data, args);
  const auto &cell_info = obj_id_with_grad_order_cell_info_.at(top_cell->obj_id_with_grad_order());
  if (status == GraphStatus::kStaticShape && cell_info->can_compile_unknown_shape_graph() &&
      !cell_info->has_construct_unknown_shape_graph()) {
    auto resource = top_cell->resource();
    MS_EXCEPTION_IF_NULL(resource);
    resource->set_func_graph(cell_info->source_func_graph());
    resource->set_optimize_graph(cell_info->source_func_graph());
    auto manager = MakeManager();
    MS_EXCEPTION_IF_NULL(manager);
    resource->set_manager(manager);
    manager->AddFuncGraph(cell_info->source_func_graph(), true);
    cell_info->source_func_graph()->set_flag(kFlagIsPyNativeBpropKernelGraph, false);
    cell_info->set_has_construct_unknown_shape_graph(true);
    cell_info->set_can_compile_unknown_shape_graph(false);
  }
  dynamic_shape_detector_->ClearResource();
  return status;
}
}  // namespace pynative
}  // namespace mindspore
