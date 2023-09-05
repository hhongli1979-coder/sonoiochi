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

#include "backend/common/graph_kernel/search_shape_calc_ops.h"
#include <vector>
#include <map>
#include <functional>

#include "include/backend/anf_runtime_algorithm.h"
#include "include/common/utils/utils.h"
#include "include/common/utils/anfalgo.h"
#include "mindspore/core/ops/array_ops.h"
#include "mindspore/core/ops/math_ops.h"
#include "mindspore/core/ops/framework_ops.h"
#include "utils/shape_utils.h"
#include "backend/common/graph_kernel/core/graph_builder.h"
#include "backend/common/graph_kernel/core/shape_cluster.h"
#include "backend/common/graph_kernel/core/graph_kernel_utils.h"

namespace mindspore::graphkernel {
bool IsSmallEnough(const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  constexpr size_t small_limit = 9;
  auto base_shape = node->Shape();
  MS_EXCEPTION_IF_NULL(base_shape);
  if (base_shape->isa<abstract::NoShape>()) {
    return true;
  } else if (base_shape->isa<abstract::Shape>()) {
    auto shape_ptr = base_shape->cast<abstract::ShapePtr>();
    MS_EXCEPTION_IF_NULL(shape_ptr);
    auto shape_vec = shape_ptr->shape();
    auto shape_size = SizeOf(shape_vec);
    if (shape_size == 0 || shape_size >= small_limit) {
      return false;
    }
  } else if (base_shape->isa<abstract::SequenceShape>()) {
    if (AnfAlgo::IsRealSquenceOutput(node)) {
      auto sequence_shape = base_shape->cast<abstract::SequenceShapePtr>();
      MS_EXCEPTION_IF_NULL(sequence_shape);
      return sequence_shape->size() < small_limit;
    }
  }
  return false;
}

bool IsIntOp(const AnfNodePtr &node) {
  auto type = node->Type();
  if (type == nullptr) {
    return false;
  }
  auto is_int = [](TypeId tid) { return tid == TypeId::kNumberTypeInt32 || tid == TypeId::kNumberTypeInt64; };
  if (type->isa<TensorType>()) {
    return is_int(type->cast<TensorTypePtr>()->element()->type_id());
  }
  if (type->isa<Tuple>()) {
    auto elements = type->cast<TuplePtr>()->elements();
    if (elements.empty()) {
      return false;
    }
    if (elements[0]->isa<TensorType>()) {
      return is_int(elements[0]->cast<TensorTypePtr>()->element()->type_id());
    }
    return is_int(elements[0]->type_id());
  }
  return is_int(type->type_id());
}

IncludeType ValidStaticShapeOps(const AnfNodePtr &node) {
  if (IsPrimitiveCNode(node, prim::kPrimTupleGetItem)) {
    return FOLLOW;
  }
  if (!IsIntOp(node)) {
    return EXCLUDE;
  }
  return IsSmallEnough(node) ? FOLLOW : EXCLUDE;
}

IncludeType ValidDynamicShapeOps(const AnfNodePtr &node) {
  if (!common::AnfAlgo::IsDynamicShape(node)) {
    return EXCLUDE;
  }
  const static PrimitiveSet sequence_prims = {prim::kPrimTensorShape,
                                              prim::kPrimShape,
                                              prim::kPrimListAppend,
                                              prim::kPrimListInsert,
                                              prim::kPrimListAppendAndInsertGrad,
                                              prim::kPrimSequenceAdd,
                                              prim::kPrimSequenceCount,
                                              prim::kPrimSequenceIndex,
                                              prim::kPrimSequenceMul,
                                              prim::kPrimSequenceSlice,
                                              prim::kPrimSequenceSliceSetItem,
                                              prim::kPrimSequenceZerosLike,
                                              prim::kPrimSequenceAddOffset,
                                              prim::kPrimSequenceSliceGrad,
                                              prim::kPrimSequenceMax,
                                              prim::kPrimSequenceMin,
                                              prim::kPrimInSequence,
                                              prim::kPrimSequenceAddN,
                                              prim::kPrimSequenceConcat};
  return IsOneOfPrimitiveCNode(node, sequence_prims) ? FOLLOW : EXCLUDE;
}

void SearchShapeCalcOps::RemoveWildGetitem(const GraphPtr &graph, std::vector<size_t> *candidates) {
  bool changed = false;
  std::set<size_t> candidates_set(candidates->begin(), candidates->end());

  for (auto iter = candidates_set.cbegin(); iter != candidates_set.cend();) {
    size_t cluster_id = *iter;
    if (IsPrimitiveCNode(nodes_[cluster_id], prim::kPrimTupleGetItem)) {
      const auto &inputs = graph->GetInputs(cluster_id);
      if (inputs.size() != 1) {
        MS_LOG(ERROR) << "Input size of GetItem(" << cluster_id << ") should be 1, but got " << inputs.size();
        candidates->clear();
        return;
      }
      auto prev_id = *(inputs.cbegin());
      if (candidates_set.count(prev_id) == 0) {
        iter = candidates_set.erase(iter);
        changed = true;
        continue;
      }
    }
    ++iter;
  }
  if (changed) {
    (void)candidates->erase(std::remove_if(candidates->begin(), candidates->end(),
                                           [&candidates_set](size_t c) { return candidates_set.count(c) == 0; }),
                            candidates->end());
  }
}

std::vector<size_t> SearchShapeCalcOps::FindCandidates(const GraphPtr &graph, size_t base_node_id,
                                                       const IncludeFunc &include_func) {
  std::vector<size_t> candidates;
  auto include = [&include_func, this, &graph, &candidates,
                  func_graph = nodes_[base_node_id]->func_graph()](size_t cluster_id) {
    const AnfNodePtr &node = nodes_[cluster_id];
    if (node->func_graph() != func_graph) {
      return EXCLUDE;
    }
    auto include_type = include_func(node);
    if (include_type == EXCLUDE) {
      return EXCLUDE;
    }
    candidates.push_back(cluster_id);
    // Do not search from clustered node again.
    if (graph->GetSize(cluster_id) > 1) {
      return NOFOLLOW;
    }
    return include_type;
  };
  graph->Dfs(base_node_id, include);
  std::reverse(candidates.begin(), candidates.end());
  return candidates;
}

void SearchShapeCalcOps::MergeGeneralShapeCalc(const GraphPtr &graph, const IncludeFunc &include_func) {
  for (int i = SizeToInt(nodes_.size()) - 1; i >= 0; i--) {
    if (graph->GetSize(IntToSize(i)) > 1) {
      continue;
    }
    auto candidates = FindCandidates(graph, IntToSize(i), include_func);
    CircleChecker circle_checker(graph);
    circle_checker.RemoveCircle(&candidates);
    RemoveWildGetitem(graph, &candidates);
    if (candidates.empty()) {
      continue;
    }
    graph->Merge(candidates);
  }
}

void SearchShapeCalcOps::MergeShapeCalcForKernelPacket(const GraphPtr &graph) {
  static const HashMap<PrimitivePtr, size_t, PrimitiveHasher, PrimitiveEqual> begin_ops = {
    {prim::kPrimReshape, 1},
    {prim::kPrimReduceSum, 1},
    {prim::kPrimReduceMin, 1},
    {prim::kPrimReduceMax, 1},
  };
  // the "TensorShape" can be directly deleted.
  static const PrimitiveSet end_ops = {prim::kPrimShape, prim::kPrimTensorShape, prim::kPrimShapeCalc};
  std::vector<size_t> basenodes;
  for (int i = SizeToInt(nodes_.size()) - 1; i >= 0; i--) {
    if (graph->GetSize(IntToSize(i)) > 1) {
      continue;
    }
    auto begin_op_iter = begin_ops.find(GetCNodePrimitive(nodes_[i]));
    if (begin_op_iter == begin_ops.end()) {
      continue;
    }
    auto cnode = nodes_[i]->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(cnode);
    auto node_idx_iter = node_idx_map_.find(cnode->input(begin_op_iter->second + 1));
    if (node_idx_iter == node_idx_map_.end()) {
      continue;
    }
    basenodes.push_back(node_idx_iter->second);
  }
  auto include_func = [](const AnfNodePtr &node) -> IncludeType {
    if (IsOneOfPrimitiveCNode(node, end_ops)) {
      return NOFOLLOW;
    }
    return IsIntOp(node) ? FOLLOW : EXCLUDE;
  };

  for (auto base_node : basenodes) {
    auto candidates = FindCandidates(graph, base_node, include_func);
    CircleChecker circle_checker(graph);
    circle_checker.RemoveCircle(&candidates);
    if (candidates.empty()) {
      continue;
    }
    graph->Merge(candidates);
  }
}

bool SearchShapeCalcOps::Run(const FuncGraphPtr &func_graph) {
  MS_EXCEPTION_IF_NULL(func_graph);
  auto graph = Graph::Build(func_graph, &nodes_, &node_idx_map_);
  MS_EXCEPTION_IF_NULL(graph);

  MergeShapeCalcForKernelPacket(graph);
  // MergeGeneralShapeCalc(graph, ValidStaticShapeOps);
  // MergeGeneralShapeCalc(graph, ValidDynamicShapeOps);

  // Rebuild func_graphs
  bool changed = false;
  auto clusters = graph->CollectClusters();
  for (const auto &cluster : clusters) {
    if (cluster.size() <= 1) {
      continue;
    }
    AnfNodePtrList old_nodes;
    (void)std::transform(cluster.cbegin(), cluster.cend(), std::back_inserter(old_nodes),
                         [this](size_t id) { return this->nodes_[id]; });
    ResetKernelInfo(old_nodes);
    (void)ReplaceNodesWithNewNode(old_nodes, func_graph, "shapecalc", "", BuildSingleGraphFromNodes,
                                  FUNC_GRAPH_ATTR_SHAPE_CALC);
    changed = true;
  }

  if (changed) {
    auto mng = func_graph->manager();
    if (mng != nullptr) {
      GkUtils::UpdateFuncGraphManager(mng, func_graph);
    }
  }
  return changed;
}
}  // namespace mindspore::graphkernel
