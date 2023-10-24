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

#ifndef MINDSPORE_CCSRC_PIPELINE_PYNATIVE_GRAD_DYNAMIC_SHAPE_ANALYZER_H
#define MINDSPORE_CCSRC_PIPELINE_PYNATIVE_GRAD_DYNAMIC_SHAPE_ANALYZER_H

#include <utility>
#include "top_cell.h"

namespace mindspore {
namespace pynative {

enum class GraphStatus { kStaticShape = 0, kDynamicShape = 1, kDynamicStructure = 2 };
struct AnalyzeData {
  AnalyzeData(const TopCellInfoPtr &top_cell, std::vector<ValuePtr> &value_args, const GraphStatus &graph_status,
              bool is_need_compile_graph)
      : top_cell(top_cell),
        value_args(std::move(value_args)),
        graph_status(graph_status),
        is_need_compile_graph(is_need_compile_graph) {}
  TopCellInfoPtr top_cell{nullptr};
  std::vector<ValuePtr> value_args;
  GraphStatus graph_status;
  bool is_need_compile_graph;
};
using AnalyzeDataPtr = std::shared_ptr<AnalyzeData>;

class CellInfo {
 public:
  explicit CellInfo(const FuncGraphPtr &source_func_graph) : source_func_graph_(source_func_graph){};
  ~CellInfo() = default;
  void set_top_cell(const TopCellInfoPtr &top_cell) { top_cell_ = top_cell; };
  TopCellInfoPtr top_cell() { return top_cell_; }
  bool can_compile_unknown_shape_graph() const { return can_compile_unknown_shape_graph_; }
  void set_can_compile_unknown_shape_graph(bool can_compile_unknown_shape_graph) {
    can_compile_unknown_shape_graph_ = can_compile_unknown_shape_graph;
  }
  FuncGraphPtr source_func_graph() { return source_func_graph_; }
  bool has_construct_unknown_shape_graph() const { return has_construct_unknown_shape_graph_; }
  void set_has_construct_unknown_shape_graph(bool has_construct_unknown_shape_graph) {
    has_construct_unknown_shape_graph_ = has_construct_unknown_shape_graph;
  }
  const GraphStatus &graph_status() const { return graph_status_; }
  void set_graphs_status(const GraphStatus &graph_status) { graph_status_ = graph_status; }
  void set_source_graph(const FuncGraphPtr &source_graph) { source_func_graph_ = source_graph; }
  void ExecutePolicy(const GraphStatus &graph_status);

 private:
  TopCellInfoPtr top_cell_{nullptr};
  FuncGraphPtr source_func_graph_{nullptr};
  GraphStatus graph_status_{GraphStatus::kStaticShape};
  size_t counter_{0};
  size_t interval_{0};
  bool has_construct_unknown_shape_graph_{false};
  bool can_compile_unknown_shape_graph_{false};
  static constexpr size_t kMaxCounter = 10;
  static constexpr size_t kMaxInterval = 10;
};
using CellInfoPtr = std::shared_ptr<CellInfo>;

struct DynamicDetectNode {
  AnfNodePtr anf_node;
  std::vector<int32_t> op_index_of_node;
  DynamicDetectNode(AnfNodePtr anf_node, std::vector<int32_t> &op_index_of_node)
      : anf_node(std::move(anf_node)), op_index_of_node(std::move(op_index_of_node)) {}
};
using DynamicDetectNodeUniquePtr = std::unique_ptr<DynamicDetectNode>;
using ObjIdWithDynamicNodesMap = mindspore::HashMap<std::string, std::vector<DynamicDetectNodeUniquePtr>>;

class DynamicShapeDetector {
 public:
  DynamicShapeDetector() = default;
  ~DynamicShapeDetector() = default;
  GraphStatus IsDynamicDetectCnodeChange(const DynamicDetectNodeUniquePtr &old_node_info, const CNodePtr &new_cnode,
                                         size_t node_index, std::vector<ValuePtr> *args);
  GraphStatus IsCnodeInputsDynamic(const CNodePtr &old_parent_node, const CNodePtr &new_parent_node, size_t node_index,
                                   const std::vector<int32_t> &old_op_index_of_cnode_inputs,
                                   std::vector<ValuePtr> *args);
  void SaveDynamicNodeInfoInFirstTime(const std::string &obj_id_with_grad_order, const AnfNodePtr &anf_node);
  GraphStatus IsGradNodeDynamic(const TopCellInfoPtr &top_cell, const AnfNodePtr &new_anf_node, size_t node_idx,
                                std::vector<ValuePtr> *args);
  GraphStatus CheckGradGraphDynamic(const TopCellInfoPtr &top_cell, const FuncGraphPtr &grad_graph, bool is_update_data,
                                    std::vector<ValuePtr> *args);
  GraphStatus CheckValueNodeInputDynamic(const CNodePtr &old_parent_node, const AnfNodePtr &new_anf_node,
                                         const AnfNodePtr &old_anf_node, size_t index, std::vector<ValuePtr> *args);
  GraphStatus CheckCNodeInputDynamic(const AnfNodePtr &new_anf_node, const AnfNodePtr &old_anf_node,
                                     const std::vector<int32_t> &old_op_index_of_cnode_inputs, size_t index);
  GraphStatus CheckParameterInputDynamic(const AnfNodePtr &new_anf_node, const AnfNodePtr &old_anf_node, size_t index);
  FuncGraphPtr optimized_graph() {
    MS_EXCEPTION_IF_NULL(optimized_graph_);
    return optimized_graph_;
  }
  void set_optimized_graph(const FuncGraphPtr &graph) { optimized_graph_ = graph; }
  void UpdateArgsInfo(const AnfNodePtr &old_node, const AnfNodePtr &new_node, std::vector<ValuePtr> *args);
  void ClearResource();

 private:
  void set_is_update_data(bool is_update_data) { is_update_data_ = is_update_data; };
  ObjIdWithDynamicNodesMap obj_id_with_dynamic_nodes_;
  mindspore::HashMap<size_t, int32_t> cnode_hash_with_op_index_;
  FuncGraphPtr optimized_graph_{nullptr};
  mindspore::HashMap<AnfNodePtr, size_t> parameter_index_;
  bool is_update_data_;
};
using DynamicShapeDetectorUniquePtr = std::unique_ptr<DynamicShapeDetector>;

class DynamicShapeAnalyzer {
 public:
  DynamicShapeAnalyzer() : dynamic_shape_detector_(std::make_unique<DynamicShapeDetector>()) {}
  ~DynamicShapeAnalyzer() = default;
  bool EnableAnalyzeDynamicShape() const { return enable_analyze_dynamic_shape_; }
  AnalyzeDataPtr AnalyzeGraph(const TopCellInfoPtr &top_cell, const FuncGraphPtr &func_graph);
  GraphStatus CheckAndUpdateGraph(const TopCellInfoPtr &top_cell, const FuncGraphPtr &grad_graph, bool is_update_data,
                                  std::vector<ValuePtr> *args);

 private:
  DynamicShapeDetectorUniquePtr dynamic_shape_detector_{nullptr};
  bool enable_analyze_dynamic_shape_{true};
  mindspore::HashMap<std::string, CellInfoPtr> obj_id_with_grad_order_cell_info_;
};
using DynamicShapeAnalyzerUniquePtr = std::unique_ptr<DynamicShapeAnalyzer>;
}  // namespace pynative
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PIPELINE_PYNATIVE_GRAD_DYNAMIC_SHAPE_COMPILER_H
