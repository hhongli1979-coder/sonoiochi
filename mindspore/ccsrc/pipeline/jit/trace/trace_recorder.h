/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_PIPELINE_JIT_TRACE_RECORDER_H_
#define MINDSPORE_CCSRC_PIPELINE_JIT_TRACE_RECORDER_H_

#include <memory>
#include <map>
#include <stack>
#include <string>
#include <unordered_map>

#include "pybind11/pybind11.h"
#include "pybind_api/ir/primitive_py.h"
#include "include/common/visible.h"
#include "ir/func_graph.h"
#include "ir/anf.h"
#include "ir/value.h"

namespace mindspore {
namespace trace {
void Capture(const py::args &args, py::object *res);
void Capture(const py::list &args, py::object *res, std::string class_name);
py::object Capture(const PrimitivePtr &prim, const py::list &args);
py::object CaptureRun(const py::args &args, const py::object &res, const py::object &prim_py);
bool IsTracing();
bool IsNestedTrace();
inline bool IsTraceTensor(const py::object &arg) { return py::hasattr(arg, "__trace__"); }
DebugInfoPtr GenerateDebugInfos(const py::list &file_names, const py::list &linenos, const std::string &name = "");
class TraceNode : public Value {
 public:
  explicit TraceNode(const AnfNodePtr node) : node_(node) {}
  TraceNode() = default;
  virtual ~TraceNode() = default;
  MS_DECLARE_PARENT(TraceNode, Value);

  py::object GetShape() const {
    auto base = node_->abstract()->BuildShape();
    auto shape = base->cast<abstract::ShapePtr>();
    const ShapeVector &shape_vector = shape->shape();
    auto ret = py::tuple(shape_vector.size());
    for (size_t i = 0; i < shape_vector.size(); ++i) {
      ret[i] = shape_vector[i];
    }
    return ret;
  }
  py::object GetDtype() const {
    auto base = node_->abstract()->BuildType();
    if (base->isa<TensorType>()) {
      base = base->cast<TensorTypePtr>()->element();
    }
    return py::cast(base);
  }
  py::object GetValue() const {
    if (!node_->abstract()->BuildValue()->ContainsValueAny()) {
      return ValueToPyData(node_->abstract()->BuildValue());
    }
    return py::none();
  }

  AnfNodePtr Get() const { return node_; }
  AbstractBasePtr ToAbstract() override { return node_->abstract(); }
  bool operator==(const Value &other) const override { return other.isa<TraceNode>() && &other == this; }

 private:
  AnfNodePtr node_;
};
using TraceNodePtr = std::shared_ptr<TraceNode>;

class TraceRecorder {
 public:
  TraceRecorder() = default;
  ~TraceRecorder() = default;
  TraceRecorder(const TraceRecorder &) = delete;
  TraceRecorder(TraceRecorder &&) = delete;
  TraceRecorder &operator=(const TraceRecorder &) = delete;
  TraceRecorder &operator=(TraceRecorder &&) = delete;

  static std::shared_ptr<TraceRecorder> GetInstance() {
    static auto trace_recorder = std::make_shared<TraceRecorder>();
    return trace_recorder;
  }

  FuncGraphPtr InitTopGraph(const DebugInfoPtr &debug_info);
  void BeginGraph(const py::object &func_name, const py::object &phase, const py::list &file_names,
                  const py::list &linenos, const py::args &args);
  void EndGraph(const py::list &file_names, const py::list &linenos, const py::args &output_args);
  void NewFuncGraphNode(const py::object &phase, const py::object &prim_res, const py::list &file_names,
                        const py::list &linenos, const py::args &inputs);
  void NewNode(const py::object &prim_obj, const py::object &prim_res, const py::list &file_names,
               const py::list &linenos, const py::object &do_signature, const py::args &inputs);
  py::object RunGraph(const py::object &phase, const py::tuple &args);

  void SyncTensorNode(const py::object &old_tensor_obj, const py::object &new_tensor_obj);
  bool BuildingTraceGraph() { return !graph_stack_.empty(); }
  bool BuildingNestedTraceGraph() { return nested_; }
  py::bool_ NestedFlagForPy() { return py::bool_(nested_); }
  void SetNestedFlag(bool flag) { nested_ = flag; }
  AnfNodePtr GetNode(const py::object &obj, const DebugInfoPtr &debug_info, bool set_abstract = false);
  AnfNodePtr GetSingleNode(const py::object &obj, const DebugInfoPtr &debug_info, bool set_abstract = false);
  py::object NewCNodeWithInfer(const py::object &prim, const py::list &file_names, const py::list &linenos,
                               const py::args &inputs);
  AnfNodePtr CNodeInfer(const CNodePtr &cnode);
  AnfNodePtr GenerateCNodeWithInfer(const PrimitivePtr &prim, const AnfNodePtrList &cnode_inputs);
  py::object ConvertCNodeToPython(const AnfNodePtr &node);
  py::object ConvertAbstractToPyObj(const AbstractBasePtr &abs, const AnfNodePtr &param);
  void Clear();
  OrderedSet<AnfNodePtr> side_effect_nodes_;

 private:
  AnfNodePtr GetTensorNode(const py::object &tensor_obj, const DebugInfoPtr &debug_info, bool set_abstract);
  AnfNodePtr GetTupleNode(const py::tuple &tuple_obj, const DebugInfoPtr &debug_info, bool set_abstract);
  AnfNodePtr GetListNode(const py::list &list_obj, const DebugInfoPtr &debug_info, bool set_abstract);
  AnfNodePtr ConvertParameterObj(const py::object &input_obj);

  void SetNode(const py::object &obj, const AnfNodePtr &node, const DebugInfoPtr &debug_info,
               bool set_abstract = false);
  void SetTupleNode(const py::tuple &tuple_obj, const AnfNodePtr &node, const DebugInfoPtr &debug_info,
                    bool set_abstract);
  void SetListNode(const py::list &list_obj, const AnfNodePtr &node, const DebugInfoPtr &debug_info, bool set_abstract);

  std::string phase_;
  py::args args_;
  std::stack<FuncGraphPtr> graph_stack_;
  std::unordered_map<std::string, AnfNodePtr> py_obj_node_map_;  // The map from py::object id() to AnfNode.
  bool nested_ = false;
};

void RegTraceRecorderPy(const py::module *m);
}  // namespace trace
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PIPELINE_JIT_TRACE_RECORDER_H_
