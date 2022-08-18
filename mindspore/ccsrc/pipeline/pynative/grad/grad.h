/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PIPELINE_PYNATIVE_GRAD_GRAD_H_
#define MINDSPORE_MINDSPORE_CCSRC_PIPELINE_PYNATIVE_GRAD_GRAD_H_

#include <memory>
#include <string>
#include <utility>
#include <stack>
#include <vector>
#include "pybind11/pybind11.h"
#include "pipeline/pynative/base.h"
#include "mindspore/ccsrc/pipeline/pynative/forward/forward.h"
#include "pipeline/pynative/grad/top_cell.h"
#include "pipeline/pynative/dynamic_shape.h"
#include "pipeline/pynative/grad/ms_function_grad.h"

namespace mindspore {
namespace pynative {
namespace py = pybind11;
class TopCellInfo;
using TopCellInfoPtr = std::shared_ptr<TopCellInfo>;

class ForwardExecutor;
using ForwardExecutorPtr = std::shared_ptr<ForwardExecutor>;
using ForwardExecutorWeakPtr = std::weak_ptr<ForwardExecutor>;

class DynamicShape;
using DynamicShapePtr = std::shared_ptr<DynamicShape>;
using DynamicShapeWeakPtr = std::weak_ptr<DynamicShape>;

class MsFunction;
using MsFunctionPtr = std::shared_ptr<MsFunction>;

class GradExecutor {
 public:
  GradExecutor() = default;
  ~GradExecutor() = default;
  explicit GradExecutor(const ForwardExecutorPtr &forward_executor = nullptr,
                        const DynamicShapePtr &dynamic_shape = nullptr)
      : forward_executor_(ForwardExecutorWeakPtr(forward_executor)),
        dynamic_shape_(DynamicShapeWeakPtr(dynamic_shape)),
        ms_function_(std::make_shared<MsFunction>()) {}

  std::function<void(const py::object &, const py::args &)> InitGraph = [this](auto &&PH1, auto &&PH2) {
    NewGraphInner(std::forward<decltype(PH1)>(PH1), std::forward<decltype(PH2)>(PH2));
  };
  std::function<void(const py::object &, const py::object &, const py::args &)> LinkGraph = [this](auto &&PH1,
                                                                                                   auto &&PH2,
                                                                                                   auto &&PH3) {
    EndGraphInner(std::forward<decltype(PH1)>(PH1), std::forward<decltype(PH2)>(PH2), std::forward<decltype(PH3)>(PH3));
  };
  std::function<py::object(const prim::GradOperationPtr &, const py::object &, const py::object &, const py::object &,
                           const py::args &)>
    RunGraph = [this](auto &&PH1, auto &&PH2, auto &&PH3, auto &&PH4, auto &&PH5) {
      return GradNetInner(std::forward<decltype(PH1)>(PH1), std::forward<decltype(PH2)>(PH2),
                          std::forward<decltype(PH3)>(PH3), std::forward<decltype(PH4)>(PH4),
                          std::forward<decltype(PH5)>(PH5));
    };

  inline TopCellInfoPtr top_cell() const {
    MS_EXCEPTION_IF_NULL(top_cell_);
    return top_cell_;
  }
  inline MsFunctionPtr ms_function() const {
    MS_EXCEPTION_IF_NULL(ms_function_);
    return ms_function_;
  }
  DynamicShapePtr dynamic_shape() const;
  bool TopCellIsNull() const { return top_cell_ == nullptr; }
  bool need_renormalize() const { return need_renormalize_; }
  bool enable_op_cache() const { return enable_op_cache_; }
  void set_top_cell(TopCellInfoPtr top_cell) { top_cell_ = std::move(top_cell); }
  bool grad_flag() const { return grad_flag_; }
  size_t grad_order() const { return grad_order_; }
  void set_grad_flag(bool flag) { grad_flag_ = flag; }
  bool need_construct_graph() const { return !grad_cell_stack_.empty() && grad_flag_; }
  // Construct grad graph for ms_function
  bool eliminate_forward() const { return eliminate_forward_; }
  void set_eliminate_forward(bool eliminate_forward) { eliminate_forward_ = eliminate_forward; }
  std::vector<TopCellInfoPtr> &top_cell_list() { return top_cell_list_; }
  void SetHookChanged(const py::object &cell) const;
  // Update forward tensors info
  void UpdateTensorInfo(const tensor::TensorPtr &new_tensor, const std::vector<tensor::TensorPtr> &pre_tensors) const;
  void UpdateForwardTensorInfoInBpropGraph(const string &op_info, const ValuePtr &op_out) const;
  void CheckGraph(const py::object &cell, const py::args &args, const std::string &cell_id);
  py::object GradNetInner(const prim::GradOperationPtr &grad, const py::object &cell, const py::object &weights,
                          const py::object &grad_position, const py::args &args);
  BaseRef RunGradGraph(bool is_cell);
  CNodePtr ConstructForwardGraph(const FrontendOpRunInfoPtr &op_run_info) const;
  py::object CheckAlreadyRun(const prim::GradOperationPtr &grad, const py::object &cell,
                             const py::object &grad_position, const py::args &args);
  void ProcessOpGradInfo(const FrontendOpRunInfoPtr &op_run_info) const;
  void EndGraphInner(const py::object &cell, const py::object &out, const py::args &args);
  void EndGraphImpl(const InputArgsInfoPtr &input_args_info, bool grad_cell_stack_is_empty);
  AnfNodePtr GetInput(const ValuePtr &v) const;
  void ClearRes();
  void ClearCellRes(const std::string &cell_id = "");

 private:
  ForwardExecutorPtr forward() const;
  FuncGraphPtr curr_g() const;
  void ClearGrad();
  void CheckNeedCompileGraph();
  void PushHighOrderGraphStack(const TopCellInfoPtr &top_cell);
  size_t GetHighOrderStackSize() const { return high_order_stack_.size(); }
  TopCellInfoPtr GetTopCell(const string &already_run_cell_id);
  std::string GetCurCellOrder() const;
  void EnableOpGraphCache(bool is_enable);
  void SaveOutputNodeMap(const std::string &obj_id, const ValuePtr &v, const CNodePtr &cnode) const;
  void DoOpGrad(const FrontendOpRunInfoPtr &op_run_info, const CNodePtr &cnode, const ValuePtr &op_out) const;
  void SaveForwardTensorInfoInBpropGraph(const pipeline::ResourcePtr &resource) const;
  AnfNodePtr GetRealInputNodeBySkipHook(const AnfNodePtr &input_node) const;
  void EraseTopCellFromTopCellList(const TopCellInfoPtr &top_cell);
  void SetBpropGraphJitLevel(const py::object &cell) const;

  // Higher derivative
  inline bool IsNestedGrad() const;
  void SwitchTopcell();
  void DoParameterReplace(const FuncGraphPtr &first_grad_fg, const std::vector<ValuePtr> &forward_args,
                          std::vector<AnfNodePtr> *inputs, ValuePtrList *weights_args);
  void MakeNestedCnode(bool has_custom_bprop, const std::vector<ValuePtr> &forward_args,
                       const pipeline::ResourcePtr &resource, const BaseRef &out);
  void PushCellStack(const std::string &cell_id);
  void PopCellStack();
  TopCellInfoPtr PopHighOrderGraphStack();
  void PushInputArgsInfoStack(const py::object &cell, const py::args &args, bool is_first_grad_cell);
  void PopInputArgsInfoStack();
  void HandleInputArgsForTopCell(const InputArgsInfoPtr &input_args_info, bool is_bprop_top) const;
  void InitResourceAndDfBuilder(const InputArgsInfoPtr &cell_info);
  void MakeNewTopGraph(const InputArgsInfoPtr &input_args_info, bool is_topest);
  void UpdateTopCellInfo(bool forward_already_run, bool need_compile_graph, bool vm_compiled) const;
  // Manage resource when run grad process.
  bool IsBpropGraph(const std::string &cell_id) const;
  bool IsCellObjIdEq(const std::string &l_cell_id, const std::string &r_cell_id) const;
  void DumpGraphIR(const std::string &filename, const FuncGraphPtr &graph) const;
  void NewGraphInner(const py::object &cell, const py::args &args);
  void NewGraphImpl(const InputArgsInfoPtr &input_args_info, bool top_cell_is_dynamic_structure);
  void SetForwardLastNodeInfo(const ValuePtr &v, const std::string &obj_id) const;
  void GetCustomBpropPrim(const py::object &cell, const py::args &args, const py::object &out,
                          const InputArgsInfoPtr &input_args_info);
  void DoGradForCustomBprop(const InputArgsInfoPtr &input_args_info, const ValuePtr &out,
                            const std::string &out_id) const;
  std::string GetAlreadyRunCellId(const std::string &cell_id) const;
  void GetGradGraph(const prim::GradOperationPtr &grad, const std::vector<AnfNodePtr> &w_args,
                    const std::vector<size_t> &p_args);
  FuncGraphPtr GetBpropGraph(const prim::GradOperationPtr &grad, std::vector<AnfNodePtr> w_args,
                             std::vector<size_t> p_args);
  std::vector<AnfNodePtr> GetWeightsArgs(const py::object &weights, const FuncGraphPtr &df_builder) const;
  void CheckParamShapeAndType(const AnfNodePtr &param, const ParameterPtr &param_node,
                              const abstract::AbstractBasePtr &input_abs,
                              const abstract::AbstractBasePtr &param_tensor_abs, const std::string &input_shape);
  void UpdateParamAbsByArgs(const std::vector<ValuePtr> &args, const FuncGraphPtr &bprop_graph);
  std::vector<size_t> GetGradPositionArgs(const py::object &grad_position, const bool get_by_position) const;
  // Manage resource for construct forward graph.
  AnfNodePtr GetObjNode(const ValuePtr &v, const std::string &obj_id) const;
  AnfNodePtr MakeValueNode(const ValuePtr &v, const std::string &obj_id) const;
  AnfNodePtr CreateMakeTupleNode(const ValuePtr &v, const std::string &obj_id) const;
  AnfNodePtr CreateTupleGetItemNode(const std::string &obj_id) const;

  bool grad_flag_{false};
  bool enable_op_cache_{true};
  bool grad_is_running_{false};
  bool need_renormalize_{false};
  bool eliminate_forward_{true};
  int custom_bprop_cell_count_{0};
  size_t cell_order_{0};
  size_t grad_order_{0};
  size_t top_cell_switch_counts_{0};

  // The cell run check graph which will be top cell
  std::string check_graph_cell_id_;
  std::string grad_operation_;
  TopCellInfoPtr top_cell_{nullptr};
  InputArgsInfoPtr top_input_args_info_{nullptr};
  // Records grad cell, the bottom is top cell. If no need construct grad graph, grad_cell_stack_ is empty
  std::stack<std::string> grad_cell_stack_;
  // Records every cell info for share, regardless of whether need construct grad graph
  std::stack<InputArgsInfoPtr> input_args_info_stack_;
  // For high grad of bprop
  std::stack<std::pair<std::string, bool>> bprop_grad_stack_;
  std::vector<std::string> bprop_cell_list_;
  // For high grad order
  std::stack<TopCellInfoPtr> high_order_stack_;
  // Use vector for keep order
  std::vector<TopCellInfoPtr> top_cell_list_;
  // Record ast code check
  mindspore::HashSet<std::string> ast_cell_check_list_;
  // Record all top cell which has been ran
  mindspore::HashMap<std::string, TopCellInfoPtr> already_run_top_cell_;
  ForwardExecutorWeakPtr forward_executor_;
  DynamicShapeWeakPtr dynamic_shape_;
  MsFunctionPtr ms_function_;
};
}  // namespace pynative
}  // namespace mindspore

#endif  // MINDSPORE_MINDSPORE_CCSRC_PIPELINE_PYNATIVE_GRAD_GRAD_H_
