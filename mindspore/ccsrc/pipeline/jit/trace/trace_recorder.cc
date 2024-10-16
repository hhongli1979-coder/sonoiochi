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

#include "mindspore/ccsrc/pipeline/jit/trace/trace_recorder.h"

#include <algorithm>
#include <mutex>

#include "utils/ms_context.h"
#include "mindspore/ops/op_def/sequence_ops.h"
#include "pipeline/jit/ps/pipeline.h"
#include "pipeline/jit/ps/parse/parse_base.h"
#include "pipeline/jit/ps/static_analysis/static_analysis.h"
#include "frontend/operator/composite/do_signature.h"
#include "include/common/debug/anf_ir_dump.h"

namespace py = pybind11;
namespace mindspore {
namespace trace {
namespace {
abstract::AbstractBasePtr GetAbstract(const py::object &obj) {
  ValuePtr val = nullptr;
  parse::ConvertData(obj, &val);
  MS_EXCEPTION_IF_NULL(val);
  const auto &abs = abstract::ToAbstract(val, nullptr, nullptr);
  MS_EXCEPTION_IF_NULL(abs);
  return abs;
}

std::string GetPyObjId(const py::object &obj) {
  py::object py_obj_str = python_adapter::CallPyFn(parse::PYTHON_MOD_PARSE_MODULE, parse::PYTHON_MOD_GET_OBJ_ID, obj);
  if (py::isinstance<py::none>(py_obj_str)) {
    MS_LOG(INTERNAL_EXCEPTION) << "The object has no id(), [" << py::str(obj.get_type()) << "] " << py::str(obj);
  }
  return py_obj_str.cast<std::string>();
}

bool IsMutable(const py::object &obj) {
  constexpr char mutable_attr[] = "__ms_mutable__";
  return py::hasattr(obj, mutable_attr) && py::cast<bool>(py::getattr(obj, mutable_attr));
}
}  // namespace

std::shared_ptr<TraceRecorder> TraceRecorder::GetInstance() {
  static std::once_flag init_once_flag;
  static std::shared_ptr<TraceRecorder> trace_recorder = nullptr;
  std::call_once(init_once_flag, [&]() {
    if (trace_recorder == nullptr) {
      trace_recorder.reset(new (std::nothrow) TraceRecorder());
    }
  });
  return trace_recorder;
}

void TraceRecorder::Clear() {
  // Clear the AnfNode in python object.
  py_obj_node_map_.clear();
  phase_.clear();
  args_ = py::tuple();
  current_node_ = nullptr;
}

void TraceRecorder::BeginGraph(const py::object &func_name, const py::object &phase, const py::args &args) {
  phase_ = py::cast<std::string>(phase);
  args_ = args;
  const auto new_graph = std::make_shared<FuncGraph>();
  if (new_graph->debug_info() != nullptr) {
    // Normalize the name and set as debug name.
    auto function_name = py::cast<std::string>(func_name);
    std::replace(function_name.begin(), function_name.end(), '.', '_');
    new_graph->debug_info()->set_name(function_name + "__trace_");
  }
  graph_stack_.push(new_graph);
  MS_LOG(DEBUG) << "Start build graph, " << new_graph << "/" << new_graph->ToString() << ", arg size: " << args.size()
                << ", args: " << py::str(py::cast<py::object>(args)) << ", phase_: " << phase_;
  for (size_t i = 0; i < args.size(); ++i) {
    const auto &param = new_graph->add_parameter();
    std::stringstream param_name_buffer;
    param_name_buffer << "arg" << i << "_val" << py::str(args[i]);
    const auto &param_name = param_name_buffer.str();
    param->set_name(param_name);
    if (param->debug_info() != nullptr) {
      param->debug_info()->set_name(param_name);
    }
    SetNode(args[i], param);
  }
}

void TraceRecorder::EndGraph(const py::args &output_args) {
  const auto &func_graph = graph_stack_.top();

  if (output_args.size() == 1) {  // Maybe function output.
    const auto &fn_res = output_args[0];
    const auto &output_node = GetNode(fn_res);
    func_graph->set_output(output_node);
  } else {  // Definitely jit block multiple outputs.
    AnfNodePtrList make_tuple_inputs = {NewValueNode(prim::kPrimMakeTuple)};
    for (size_t i = 0; i < output_args.size(); ++i) {
      (void)make_tuple_inputs.emplace_back(GetNode(output_args[i]));
    }
    auto make_tuple_node = func_graph->NewCNode(make_tuple_inputs);
    func_graph->set_output(make_tuple_node);
  }
  MS_LOG(DEBUG) << "End build graph, " << func_graph << "/" << func_graph->ToString() << ", phase_: " << phase_;
#ifdef ENABLE_DUMP_IR
  const auto &context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context);
  if (context->CanDump(kIntroductory)) {
    DumpIR("jit_trace_" + func_graph->ToString() + ".ir", func_graph);
  }
#endif
  // Run compile pipeline with func graph.
  auto graph_executor = mindspore::pipeline::GraphExecutorPy::GetInstance();
  (void)graph_executor->CompileInner(func_graph, args_, py::dict(), phase_, true, true);
  MS_LOG(DEBUG) << "End compile pipeline.";

  graph_stack_.pop();
  Clear();
}

void TraceRecorder::NewNode(const py::object &prim_obj, const py::object &prim_res, const py::args &inputs) {
  MS_LOG(DEBUG) << "NewNode, prim_obj: " << py::str(prim_obj) << ", prim_res: " << py::str(prim_res)
                << ", inputs size: " << inputs.size() << ", inputs: " << py::str(py::cast<py::object>(inputs));
  AnfNodePtrList node_inputs;
  AbstractBasePtrList abs_inputs;
  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto &node = GetNode(inputs[i]);
    MS_EXCEPTION_IF_NULL(node);
    (void)node_inputs.emplace_back(node);
    if (node->abstract() != nullptr) {
      (void)abs_inputs.emplace_back(node->abstract());
    } else {
      (void)abs_inputs.emplace_back(GetAbstract(inputs[i]));
    }
    MS_LOG(DEBUG) << "Add input, " << node->DebugString();
  }
  const auto &prim_py = std::make_shared<PrimitivePy>(prim_obj);
  const auto &cnode = prim::GenerateCNode(graph_stack_.top(), prim_py->name(), prim_py, abs_inputs, node_inputs);
  MS_LOG(DEBUG) << "New cnode: " << cnode->DebugString();
  SetNode(prim_res, cnode);
  current_node_ = cnode;
}

AnfNodePtr TraceRecorder::GetNode(const py::object &obj, bool set_abstract) {
  if (py::isinstance<tensor::MetaTensor>(obj)) {
    const auto &tensor = obj.cast<tensor::TensorPtr>();
    MS_EXCEPTION_IF_NULL(tensor);
    // Get the preceding CNode firstly.
    if (tensor->has_user_data("__node__")) {
      const auto &node = tensor->user_data<AnfNode>("__node__");
      MS_EXCEPTION_IF_NULL(node);
      MS_LOG(DEBUG) << "Get node from [" << py::str(obj.get_type()) << "] " << py::str(obj) << ", "
                    << node->DebugString();
      return node;
    }
    // No preceding node, create a ValueNode.
    const auto &value_node = NewValueNode(tensor);
    value_node->set_abstract(GetAbstract(obj));
    return value_node;
  } else if (py::isinstance<py::tuple>(obj)) {
    const py::tuple &obj_tuple = py::cast<py::tuple>(obj);
    // Find the object firstly.
    const auto &obj_str = GetPyObjId(obj_tuple);
    MS_LOG(DEBUG) << "To find node by tuple, whose obj id: " << obj_str << ", obj: " << py::str(obj);
    auto iter = py_obj_node_map_.find(obj_str);
    if (iter != py_obj_node_map_.cend()) {
      MS_LOG(DEBUG) << "Found preceding node by tuple obj id: " << obj_str << ", obj: " << py::str(obj)
                    << ", node: " << iter->second->DebugString();
      return iter->second;
    }
    // Create MakeTuple CNode.
    AnfNodePtrList make_tuple_inputs = {NewValueNode(prim::kPrimMakeTuple)};
    for (size_t i = 0; i < obj_tuple.size(); ++i) {
      const auto &node = GetNode(obj_tuple[i]);
      (void)make_tuple_inputs.emplace_back(node);
    }
    const auto &make_tuple_cnode = graph_stack_.top()->NewCNodeInOrder(make_tuple_inputs);
    if (set_abstract) {
      make_tuple_cnode->set_abstract(GetAbstract(obj_tuple));
    }
    py_obj_node_map_[obj_str] = make_tuple_cnode;
    MS_LOG(DEBUG) << "Not found preceding node by tuple obj id: " << obj_str << ", obj: " << py::str(obj)
                  << ", new node: " << make_tuple_cnode->DebugString();
    return make_tuple_cnode;
  } else if (py::isinstance<py::list>(obj)) {
    const py::list &obj_list = py::cast<py::list>(obj);
    // Create MakeList CNode for py::list each time.
    AnfNodePtrList make_list_inputs = {NewValueNode(prim::kPrimMakeList)};
    for (size_t i = 0; i < obj_list.size(); ++i) {
      const auto &node = GetNode(obj_list[i]);
      (void)make_list_inputs.emplace_back(node);
    }
    const auto &list_cnode = graph_stack_.top()->NewCNodeInOrder(make_list_inputs);
    if (set_abstract) {
      list_cnode->set_abstract(GetAbstract(obj_list));
    }
    return list_cnode;
  }
  Clear();
  MS_LOG(INTERNAL_EXCEPTION) << "Not support [" << py::str(obj.get_type()) << "] " << py::str(obj);
}

void TraceRecorder::SetNode(const py::object &obj, const AnfNodePtr &node, bool set_abstract) {
  if (py::isinstance<tensor::MetaTensor>(obj)) {
    const auto &tensor = obj.cast<tensor::TensorPtr>();
    MS_EXCEPTION_IF_NULL(tensor);
    tensor->set_user_data<AnfNode>("__node__", node);
    MS_LOG(DEBUG) << "Set node to [" << py::str(obj.get_type()) << "] " << py::str(obj) << ", " << node->DebugString();
    if (set_abstract) {
      node->set_abstract(GetAbstract(obj));
    }
    return;
  } else if (py::isinstance<py::tuple>(obj)) {
    const py::tuple &obj_tuple = py::cast<py::tuple>(obj);
    if (!IsMutable(obj_tuple)) {
      const auto &obj_str = GetPyObjId(obj_tuple);
      py_obj_node_map_[obj_str] = node;
      MS_LOG(DEBUG) << "Set node for tuple, whose obj id: " << obj_str << ", [" << py::str(obj.get_type()) << "] "
                    << py::str(obj) << ", " << node->DebugString();
      if (set_abstract) {
        node->set_abstract(GetAbstract(obj));
      }
      return;
    }
    // It's mutable tuple.
    for (size_t i = 0; i < obj_tuple.size(); ++i) {
      // Create Tuple GetItem CNode.
      AnfNodePtrList tuple_getitem_inputs = {NewValueNode(prim::kPrimTupleGetItem)};
      (void)tuple_getitem_inputs.emplace_back(node);
      (void)tuple_getitem_inputs.emplace_back(NewValueNode(SizeToLong(i)));
      const auto &getitem_cnode = graph_stack_.top()->NewCNodeInOrder(tuple_getitem_inputs);
      SetNode(obj_tuple[i], getitem_cnode, set_abstract);
    }
    return;
  } else if (py::isinstance<py::list>(obj)) {
    const py::list &obj_list = py::cast<py::list>(obj);
    if (!IsMutable(obj_list)) {
      if (set_abstract) {
        node->set_abstract(GetAbstract(obj));
      }
      return;  // Just return, get node by GetNode(obj) if need.
    }
    // It's mutable list.
    for (size_t i = 0; i < obj_list.size(); ++i) {
      // Create List GetItem CNode.
      AnfNodePtrList list_getitem_inputs = {NewValueNode(prim::kPrimListGetItem)};
      (void)list_getitem_inputs.emplace_back(node);
      (void)list_getitem_inputs.emplace_back(NewValueNode(SizeToLong(i)));
      const auto &getitem_cnode = graph_stack_.top()->NewCNodeInOrder(list_getitem_inputs);
      SetNode(obj_list[i], getitem_cnode, set_abstract);
    }
    return;
  }
  Clear();
  MS_LOG(INTERNAL_EXCEPTION) << "Not support [" << py::str(obj.get_type()) << "] " << py::str(obj);
}

void RegTraceRecorderPy(const py::module *m) {
  (void)py::class_<TraceRecorder, std::shared_ptr<TraceRecorder>>(*m, "TraceRecorder")
    .def_static("get_instance", &TraceRecorder::GetInstance, "Get trace manager instance.")
    .def("begin_graph", &TraceRecorder::BeginGraph, "Start a new graph.")
    .def("end_graph", &TraceRecorder::EndGraph, "Finish graph building.")
    .def("new_node", &TraceRecorder::NewNode, "Append a new CNode into current graph.");
}
}  // namespace trace
}  // namespace mindspore
