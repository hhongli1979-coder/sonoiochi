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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PIPELINE_PYNATIVE_GRAD_DYNAMIC_SHAPE_H_
#define MINDSPORE_MINDSPORE_CCSRC_PIPELINE_PYNATIVE_GRAD_DYNAMIC_SHAPE_H_

#include <memory>
#include <utility>
#include <vector>
#include <string>
#include "pipeline/pynative/grad/top_cell.h"
#include "pipeline/pynative/forward/do_infer.h"
namespace mindspore {
namespace pynative {
struct NodeInfo {
  NodeInfo() = default;
  explicit NodeInfo(const TensorGradType &grad_type, size_t op_index = 0, ValuePtr value = nullptr)
      : grad_type(grad_type), op_index(op_index), value(std::move(value)) {}
  TensorGradType grad_type;
  size_t op_index{};
  ValuePtr value;
};

struct DynamicDetectNodeInfo {
  DynamicDetectNodeInfo() = default;
  DynamicDetectNodeInfo(PrimitivePtr op_prim, abstract::AbstractBasePtrList input_abs,
                        abstract::AbstractBasePtr out_abs)
      : op_prim(std::move(op_prim)), input_abs(std::move(input_abs)), out_abs(std::move(out_abs)) {}
  PrimitivePtr op_prim{nullptr};
  abstract::AbstractBasePtrList input_abs{};
  abstract::AbstractBasePtr out_abs{nullptr};
  bool is_graph_node{false};
  std::vector<std::pair<std::string, NodeInfo>> inputs;
  std::string graph_phase;
};
using DynamicDetectNodeInfoPtr = std::shared_ptr<DynamicDetectNodeInfo>;
using CellIdWithDynamicNodesMap =
  mindspore::HashMap<std::string, mindspore::HashMap<std::string, std::vector<DynamicDetectNodeInfoPtr>>>;

class DynamicDetect {
 public:
  DynamicDetect() = default;
  virtual ~DynamicDetect() = default;
  bool IsNeedSaveDynamicDetectNodes(const TopCellInfoPtr &top_cell, bool use_dynamic_shape_process);
  void SaveDynamicDetectNodeInfoInFirstTime(const TopCellInfoPtr &top_cell, const DynamicDetectNodeInfoPtr &node,
                                            size_t node_idx);
  bool IsDynamicDetectInputChange(const std::vector<std::pair<std::string, NodeInfo>> &old_inputs,
                                  const std::vector<std::pair<std::string, NodeInfo>> &new_inputs);
  bool IsDynamicDetectNodeInfoChange(const NodeInfo &old_node_info, const NodeInfo &new_node_info);
  void BuildDynamicDetectNodeInput(const ValuePtr &input, std::vector<std::pair<std::string, NodeInfo>> *node_inputs,
                                   const std::string &value_idx);
  bool IsNodeDynamic(const TopCellInfoPtr &top_cell, const DynamicDetectNodeInfoPtr &node, size_t node_idx);
  void Clear() { cell_id_with_dynamic_detect_nodes_.clear(); }

 protected:
  virtual bool ProcessTensorInfo(const NodeInfo &old_node_info, const NodeInfo &new_node_info) = 0;
  virtual std::pair<std::string, NodeInfo> AddNodeInfo(const tensor::TensorPtr &tensor,
                                                       const std::string &value_idx) = 0;
  CellIdWithDynamicNodesMap cell_id_with_dynamic_detect_nodes_;
  bool is_graph_dynamic_{false};
};
class NodeDynamicDetect : public DynamicDetect {
 public:
  NodeDynamicDetect() = default;
  ~NodeDynamicDetect() = default;
  bool CheckNodeDynamic(const TopCellInfoPtr &top_cell, const ValuePtrList &inputs,
                        const DynamicDetectNodeInfoPtr &node);

 protected:
  std::pair<std::string, NodeInfo> AddNodeInfo(const tensor::TensorPtr &tensor, const std::string &value_idx) override;
  bool ProcessTensorInfo(const NodeInfo &old_node_info, const NodeInfo &new_node_info) override;

 private:
  std::vector<std::pair<std::string, NodeInfo>> BuildDynamicDetectNodeInputs(const ValuePtrList &inputs);
  std::mutex async_mutex_;
};
using NodeDynamicDetectUniquePtr = std::unique_ptr<NodeDynamicDetect>;

class GradNodeDynamicDetect : public DynamicDetect {
 public:
  bool CheckGradNodeDynamic(const TopCellInfoPtr &top_cell, const DynamicDetectNodeInfoPtr &node, size_t op_index);
  DynamicDetectNodeInfoPtr TransformDynamicDetectNode(const AnfNodePtr &node, size_t node_idx);

 protected:
  std::pair<std::string, NodeInfo> AddNodeInfo(const tensor::TensorPtr &tensor, const std::string &value_idx) override;
  bool ProcessTensorInfo(const NodeInfo &old_node_info, const NodeInfo &new_node_info) override;

 private:
  void BuildDynamicDetectGradNodeInput(const AnfNodePtr &node, const std::string &index,
                                       std::vector<std::pair<std::string, NodeInfo>> *detect_node_info);
  mindspore::HashMap<size_t, size_t> cnode_hash_with_op_index_;
};
using GradNodeDynamicDetectUniquePtr = std::unique_ptr<GradNodeDynamicDetect>;

class DynamicShapeStrategy {
 public:
  DynamicShapeStrategy() = default;
  ~DynamicShapeStrategy() = default;
  bool IsNeedDoUnknownShapeInfer(const TopCellInfoPtr &top_cell) const;
  bool IsNeedCheckGradGraphDynamic(const TopCellInfoPtr &top_cell) const;
  bool IsNeedChangeTopCellToUnknownShape(const TopCellInfoPtr &top_cell) const;
  inline void set_enable_unknown_shape(bool enable_unknown_shape) { enable_unknown_shape_ = enable_unknown_shape; }
  inline bool enable_unknown_shape() const { return enable_unknown_shape_; }

 private:
  bool enable_unknown_shape_{true};
};
using DynamicShapeStrategyPtr = std::shared_ptr<DynamicShapeStrategy>;

struct CellArgsInfoForSetInputs {
  CellArgsInfoForSetInputs() = default;
  ~CellArgsInfoForSetInputs() = default;
  CellArgsInfoForSetInputs(std::vector<std::string> id_vec, abstract::BaseShapePtrList arg_base_shape_vec)
      : arg_id_vec(std::move(id_vec)), arg_base_shape_vec(std::move(arg_base_shape_vec)) {}

  std::vector<std::string> arg_id_vec;
  abstract::BaseShapePtrList arg_base_shape_vec;
};

class TopCellUnknownShapeDetect {
 public:
  TopCellUnknownShapeDetect() : grad_infer_operation_(std::make_shared<InferOperation>()) {}
  ~TopCellUnknownShapeDetect() = default;

  void SetDynamicInput(const py::object &obj, const py::args &args);
  void TryChangeTopCellToUnknownShape(const std::string &obj_id, const CellArgsInfoForSetInputs &cur_args_info,
                                      bool is_auto_detect);
  void UpdateArgsAbsToUnknownShapeAbs(const py::object &obj, const py::args &args);

  InferOperationPtr grad_infer_operation() const { return grad_infer_operation_; }
  void Clear() {
    obj_with_by_inputs_.clear();
    obj_id_args_info_by_set_inputs_.clear();
  }

 private:
  // pre top cell is already unknown shape, args shape is current input, check whether the requirements are met through
  // shape comparison.
  bool CanFindMatchedUnknownShapeTopCell(const TopCellInfoPtr &pre_top_cell,
                                         const abstract::BaseShapePtrList &cur_args_shape);
  bool SetTopCellUnknownShape(const TopCellInfoPtr &cur_top_cell, const TopCellInfoPtr &pre_top_cell,
                              const abstract::BaseShapePtrList &args_shape);
  void ChangeTopCellToUnknownShape(const TopCellInfoPtr &top_cell,
                                   const abstract::BaseShapePtrList &args_unknown_shape);
  void UpdateUnknownShapeAbsCache(const std::vector<string> &input_arg_id_vec,
                                  const std::vector<ValuePtr> &input_arg_value_vec,
                                  const std::vector<abstract::BaseShapePtr> &args_base_shape);

  // Like TrainOneStep, it is a cell and run first, top cell create first, but set inputs set in main cell
  // and run later, so need change top cell to unknown shape too.
  // class C2:
  //    def construct(self):
  //      ...
  // class C1:
  //    def construct(self,c,x):
  //        self.c(x)
  //        ...
  // obj = C2
  // obj.set_inputs();
  // TrainOneStep(C1(obj,x))
  void UpdatePossibleTopCellToUnknownShape(const TopCellInfoPtr &cur_top_cell,
                                           const std::vector<string> &cur_arg_id_vec,
                                           const abstract::BaseShapePtrList &cur_args_shape);

  // Obj id(cell or function) with set inputs
  InferOperationPtr grad_infer_operation_{nullptr};
  // Obj id(cell or function) with work
  mindspore::HashSet<std::string> obj_with_by_inputs_;
  // Obj id with its args base shape
  mindspore::HashMap<std::string, CellArgsInfoForSetInputs> obj_id_args_info_by_set_inputs_;
};
using TopCellUnknownShapeDetectPtr = std::shared_ptr<TopCellUnknownShapeDetect>;

class DynamicShape {
 public:
  DynamicShape()
      : top_cell_dynamic_detect_ptr_(std::make_shared<TopCellUnknownShapeDetect>()),
        node_dynamic_detect_ptr_(std::make_unique<NodeDynamicDetect>()),
        grad_node_dynamic_detect_ptr_(std::make_unique<GradNodeDynamicDetect>()),
        dynamic_shape_strategy_(std::make_shared<DynamicShapeStrategy>()) {}
  ~DynamicShape() = default;
  bool EnableUnknownShape() const { return dynamic_shape_strategy_->enable_unknown_shape(); }
  py::object GetDynamicInput(const py::object &actual_input);
  void SaveUnknownShapeAbsFromJit(const ValuePtr &v, const AbstractBasePtr &abs, size_t index);

  // For node dynamic struct check
  bool CheckNodeDynamic(const TopCellInfoPtr &top_cell, const ValuePtrList &inputs,
                        const DynamicDetectNodeInfoPtr &node) {
    return node_dynamic_detect_ptr_->CheckNodeDynamic(top_cell, inputs, node);
  }
  // For top cell unknown shape
  void SetDynamicInput(const py::object &obj, const py::args &args) {
    top_cell_dynamic_detect_ptr_->SetDynamicInput(obj, args);
  }
  void TryChangeTopCellToUnknownShape(const std::string &obj_id, const CellArgsInfoForSetInputs &cur_args_info,
                                      bool is_auto_detect) {
    top_cell_dynamic_detect_ptr_->TryChangeTopCellToUnknownShape(obj_id, cur_args_info, is_auto_detect);
  }
  void UpdateArgsAbsToUnknownShapeAbs(const py::object &obj, const py::args &args) {
    top_cell_dynamic_detect_ptr_->UpdateArgsAbsToUnknownShapeAbs(obj, args);
  }
  void Clear() {
    node_dynamic_detect_ptr_->Clear();
    grad_node_dynamic_detect_ptr_->Clear();
  }
  bool IsNeedSaveDynamicDetectNodes(const TopCellInfoPtr &top_cell, bool use_dynamic_shape_process) const {
    return node_dynamic_detect_ptr_->IsNeedSaveDynamicDetectNodes(top_cell, use_dynamic_shape_process);
  }
  bool IsNeedSaveDynamicDetectGradNodes(const TopCellInfoPtr &top_cell, bool use_dynamic_shape_process) const {
    return grad_node_dynamic_detect_ptr_->IsNeedSaveDynamicDetectNodes(top_cell, use_dynamic_shape_process);
  }
  bool CheckGradGraphDynamic(const TopCellInfoPtr &top_cell, const FuncGraphPtr &grad_graph);
  void DoGradInfer(const OpGradInfoPtr &op_grad_info) {
    top_cell_dynamic_detect_ptr_->grad_infer_operation()->DoGradInfer(op_grad_info);
  }
  void SetNodeAbsCacheByValue(const FrontendOpRunInfoPtr &op_run_info, const abstract::AbstractBasePtr &abs) {
    top_cell_dynamic_detect_ptr_->grad_infer_operation()->SetNodeAbsCacheByValue(op_run_info, abs);
  }
  AbstractBasePtr GetNodeAbsById(const std::string &arg_id) {
    return top_cell_dynamic_detect_ptr_->grad_infer_operation()->GetNodeAbsById(arg_id);
  }
  void ClearGradNodeAbsMap() { top_cell_dynamic_detect_ptr_->grad_infer_operation()->ClearNodeAbsCache(); }
  DynamicShapeStrategyPtr dynamic_shape_strategy() const { return dynamic_shape_strategy_; }

 private:
  TopCellUnknownShapeDetectPtr top_cell_dynamic_detect_ptr_{nullptr};
  NodeDynamicDetectUniquePtr node_dynamic_detect_ptr_{nullptr};
  GradNodeDynamicDetectUniquePtr grad_node_dynamic_detect_ptr_{nullptr};
  DynamicShapeStrategyPtr dynamic_shape_strategy_;
};
using DynamicShapePtr = std::shared_ptr<DynamicShape>;
}  // namespace pynative
}  // namespace mindspore

#endif  // MINDSPORE_MINDSPORE_CCSRC_PIPELINE_PYNATIVE_GRAD_DYNAMIC_SHAPE_H_
