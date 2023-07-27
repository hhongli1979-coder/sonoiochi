/**
 * Copyright 2022-2023 Huawei Technologies Co., Ltd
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

#include "compiler.h"
#include "func_graph_builder.h"
#include "utils.h"
#include "include/common/utils/convert_utils_py.h"
#include "include/common/debug/anf_ir_dump.h"
#include "ir/func_graph.h"
#include "pipeline/jit/graph_jit/graph_compiler/parser/byte_code_parser.h"
#include "pipeline/jit/ps/pipeline.h"
#include "pipeline/pynative/pynative_execute.h"

namespace mindspore {
namespace jit {
namespace graph {

namespace {
// Reference : method _generate_run_args of _MindsporeFunctionExecutor in api.py
// Parameters should be eliminated in the following case：
// 1.Constant Tensor, reason : constant folding
// 2.Constant Scalar(exclude those will be broaden), reason : constant folding
// 3.None, reason : reason : constant folding or not use
// 4.Other(Graph Not Support)
bool IsValidRunArg(const py::object &obj, bool enable_tuple_broaden) {
  if (GraphUtils::IsTensor(obj)) {
    if (GraphUtils::HasInit(obj)) {
      (void)python_adapter::CallPyObjMethod(obj, "init_data");
    }
    return !GraphUtils::IsConst(obj);
  }
  return GraphUtils::IsMutable(obj) || GraphUtils::IsGradForScalar(obj) ||
         (enable_tuple_broaden && GraphUtils::IsTupleCanBroaden(obj));
}
}  // namespace

CallableGraph Compiler::Compile(const PyFunctionObject &func, const PyFrameObject &frame, std::string &phase) {
  const PyCodeObject *code = frame.f_code;
  std::string func_name = py::cast<py::object>(code->co_name).cast<std::string>();
  std::string arg_dsc = "";
  int arg_cnt = code->co_argcount;
  if (phase.empty()) {
    for (int i = 0; i < arg_cnt; i++) {
      PyObject *obj = PyTuple_GET_ITEM(code->co_varnames, i);
      py::object para = py::cast<py::object>(PyDict_GetItem(frame.f_locals, obj));
      ValuePtr converted = nullptr;
      bool succ = parse::ConvertData(para, &converted);
      if (!succ) {
        MS_LOG(EXCEPTION) << "Fail to convert the argument, args " << py::str(para);
      }
      auto abstract = abstract::FromValue(converted, false);
      arg_dsc += "_" + abstract->ToString();
    }
    phase = py::cast<py::object>(code->co_filename).cast<std::string>() + "_" + std::to_string(code->co_firstlineno) +
            "_" + func_name + arg_dsc + ".graph_jit";
  }

  bool enable_tuple_broaden = GraphUtils::IsTupleBroadenEnable(py::cast<py::object>((PyObject *)&func));
  CallableGraph callable = [func_name, enable_tuple_broaden, phase](PyObject *args, PyObject *kwargs) -> PyObject * {
    MS_EXCEPTION_IF_CHECK_FAIL(PyTuple_Check(args), "Excepted a Tuple Object for run args.");
    MS_EXCEPTION_IF_CHECK_FAIL(((kwargs == nullptr) || PyDict_Check(kwargs)),
                               "Excepted nullptr or a Dict Object for run kwargs.");
    py::list new_args;
    for (Py_ssize_t index = 0; index < PyTuple_Size(args); index++) {
      py::object arg = py::cast<py::object>(PyTuple_GetItem(args, index));
      if (IsStubTensor(arg)) {
        arg = python_adapter::CallPyObjMethod(arg, "stub_sync");
      }
      // self or invalid arg should not as run args
      if (!IsValidRunArg(arg, enable_tuple_broaden) ||
          (index == 0 && !GraphUtils::IsTensor(arg) && py::hasattr(arg, common::SafeCStr(func_name)))) {
        continue;
      }
      new_args.append(arg);
    }
    py::dict kwargs_dict = (kwargs == nullptr) ? py::dict() : py::cast<py::dict>(kwargs);
    for (auto [key, value] : kwargs_dict) {
      MS_LOG(DEBUG) << "kwargs : [" << py::cast<std::string>(key) << ", " << py::cast<std::string>(value) << "]";
      auto arg = py::cast<py::object>(value);
      if (IsValidRunArg(arg, enable_tuple_broaden)) {
        new_args.append(arg);
      }
    }
    py::object ret = mindspore::pipeline::GraphExecutorPy::GetInstance()->Run(py::tuple(new_args), py::str(phase));
    int mode = MsContext::GetInstance()->get_param<int>(MS_CTX_EXECUTION_MODE);
    auto executor = pynative::PyNativeExecutor::GetInstance();
    if (mode == kPynativeMode && executor->grad_flag()) {
      executor->grad_executor()->jit()->set_graph_phase(phase);
      executor->GradJit(ret, py::tuple(new_args));
    }
    ret = python_adapter::CallPyFn("mindspore.common.api", "_convert_python_data", ret);
    ret.inc_ref();
    return ret.ptr();
  };

  auto graph_executor = mindspore::pipeline::GraphExecutorPy::GetInstance();
  if (graph_executor->HasCompiled(phase)) {
    return callable;
  }

  arg_cnt = code->co_argcount + code->co_kwonlyargcount;
  if (code->co_flags & CO_VARARGS) {
    arg_cnt++;
  }
  py::tuple args = py::reinterpret_steal<py::tuple>(PyTuple_New(arg_cnt));
  py::list locals = py::reinterpret_steal<py::list>(PyDict_Values(frame.f_locals));
  for (Py_ssize_t i = 0; i < arg_cnt; i++) {
    auto arg = py::cast<py::object>(locals[i]);
    if (IsStubTensor(arg)) {
      arg = python_adapter::CallPyObjMethod(arg, "stub_sync");
    }
    args[i] = std::move(arg.ptr());
  }
  py::dict kwargs = (code->co_flags & CO_VARKEYWORDS) == 0x0 ? py::dict() : py::cast<py::dict>(locals[arg_cnt]);
  auto byteCodeParser = std::make_shared<ByteCodeParser>(func);
  ir::FunctionNodePtr func_node = byteCodeParser->Parse();
  FuncGraphPtr graph = FuncGraphBuilder::BuildFuncGraph(func_node, args, kwargs);
  if (graph == nullptr) {
    return nullptr;
  }
  if (args.size() > 0 && !GraphUtils::IsTensor(py::cast<py::object>(*args.begin())) &&
      py::hasattr(*args.begin(), common::SafeCStr(func_name))) {
    args = py::reinterpret_steal<py::tuple>(PyTuple_GetSlice(args.ptr(), 1, args.size()));
  }
  py::list new_args;
  for (size_t i = 0; i < args.size(); i++) {
    if (i != (size_t)code->co_argcount) {
      new_args.append(args[i]);
    } else {
      if (code->co_flags & CO_VARARGS) {
        MS_EXCEPTION_IF_CHECK_FAIL(py::isinstance<py::tuple>(args[i]), "Var args must be a tuple");
        for (const auto &var_arg : py::cast<py::tuple>(args[i])) {
          new_args.append(var_arg);
        }
      } else {
        new_args.append(args[i]);
      }
    }
  }
  args = py::cast<py::tuple>(new_args);
  (void)graph_executor->CompileInner(graph, args, kwargs, phase, true);

  return callable;
}
}  // namespace graph
}  // namespace jit
}  // namespace mindspore
