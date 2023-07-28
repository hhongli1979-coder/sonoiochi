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
#include "pipeline/jit/graph_jit/utils/utils.h"
#include <opcode.h>
#include "pybind11/pybind11.h"
#include "utils/log_adapter.h"
#include "pipeline/jit/graph_jit/utils/opcode_util.h"

namespace mindspore {
namespace jit {
namespace graph {

namespace py = pybind11;

std::string GetStopTraceReasonDesc(StopTraceReason res) {
  switch (res) {
#define STOP_TRACE_REASON_KIND(kind, description) \
  case k##kind: {                                 \
    return description;                           \
  }
#include "stop_trace_reason.def"
#undef STOP_TRACE_REASON_KIND
    default: {
      MS_EXCEPTION_IF_CHECK_FAIL(false, "Undefined STOP_TRACE_REASON " + static_cast<uint8_t>(res));
      return "";
    }
  }
}

std::string GetInlineReasonDesc(InlineReason res) {
  switch (res) {
#define INLINE_REASON_KIND(kind, description) \
  case k##kind: {                             \
    return description;                       \
  }
#include "inline_reason.def"
#undef INLINE_REASON_KIND
    default: {
      MS_EXCEPTION_IF_CHECK_FAIL(false, "Undefined INLINE_REASON " + static_cast<uint8_t>(res));
      return "";
    }
  }
}

std::string GetLoopUnrollingReasonDesc(LoopUnrollingReason res) {
  switch (res) {
#define LOOP_UNROLLING_REASON_KIND(kind, description) \
  case k##kind: {                                     \
    return description;                               \
  }
#include "loop_unrolling_reason.def"
#undef LOOP_UNROLLING_REASON_KIND
    default: {
      MS_EXCEPTION_IF_CHECK_FAIL(false, "Undefined LOOP_UNROLLING_REASON " + static_cast<uint8_t>(res));
      return "";
    }
  }
}

std::string Utils::GetPyName(PyObject *obj) {
  const char *str = PyUnicode_AsUTF8(obj);
  return str != nullptr ? std::string(str) : "";
}

int Utils::GetBranchDestIndex(int op, int arg, int ci) {
  switch (op) {
    case SETUP_WITH:    /* fall-through */
    case SETUP_FINALLY: /* fall-through */
    case JUMP_FORWARD:  /* fall-through */
    case FOR_ITER:
      return ci + 1 + arg / sizeof(_Py_CODEUNIT);
    case JUMP_IF_FALSE_OR_POP:  /* fall-through */
    case JUMP_IF_TRUE_OR_POP:   /* fall-through */
    case POP_JUMP_IF_FALSE:     /* fall-through */
    case POP_JUMP_IF_TRUE:      /* fall-through */
    case JUMP_IF_NOT_EXC_MATCH: /* fall-through */
    case JUMP_ABSOLUTE:
      return arg / sizeof(_Py_CODEUNIT);
    default:
      break;
  }
  return -1;
}

int Utils::GetBranchDestArg(int op, int jump_bci, int curr_bci) {
  switch (op) {
    case SETUP_WITH:    /* fall-through */
    case SETUP_FINALLY: /* fall-through */
    case JUMP_FORWARD:  /* fall-through */
    case FOR_ITER:
      MS_EXCEPTION_IF_CHECK_FAIL(jump_bci > curr_bci, "invalid jump bci: " + std::to_string(jump_bci) +
                                                        " current bci: " + std::to_string(curr_bci));
      return (jump_bci - curr_bci - 1) * sizeof(_Py_CODEUNIT);
    case JUMP_IF_FALSE_OR_POP:  /* fall-through */
    case JUMP_IF_TRUE_OR_POP:   /* fall-through */
    case POP_JUMP_IF_FALSE:     /* fall-through */
    case POP_JUMP_IF_TRUE:      /* fall-through */
    case JUMP_IF_NOT_EXC_MATCH: /* fall-through */
    case JUMP_ABSOLUTE:
      return jump_bci * sizeof(_Py_CODEUNIT);
    default:
      MS_EXCEPTION_IF_CHECK_FAIL(false, "undefined branch opcode: " + GetOpName(op));
      break;
  }
  return -1;
}

bool Utils::IsRelativeJump(int op) { return code::GetOpcodeInfo(op).flag_ & code::kJRel; }
bool Utils::IsAbsoluteJump(int op) { return code::GetOpcodeInfo(op).flag_ & code::kJAbs; }
bool Utils::IsNameRelated(int op) { return code::GetOpcodeInfo(op).flag_ & code::kNamed; }
bool Utils::IsCallOp(int op) { return code::GetOpcodeInfo(op).flag_ & code::kCall; }
bool Utils::IsNonFall(int op) { return code::GetOpcodeInfo(op).flag_ & code::kNoFall; }
bool Utils::IsIfJump(int op) { return (code::GetOpcodeInfo(op).flag_ & (code::kJAbs | code::kNoFall)) == code::kJAbs; }
bool Utils::IsLocalAaccessOp(int op) { return code::GetOpcodeInfo(op).flag_ & code::kLocalAccess; }
// it is PyCellObject access op, only used for cell/free/closure
bool Utils::IsCellAccessOp(int op) { return code::GetOpcodeInfo(op).flag_ & code::kCellAccess; }
bool Utils::IsGeneralNoSideEffectOp(int op) { return code::GetOpcodeInfo(op).flag_ & code::kGeneralNoSideEffect; }
bool Utils::IsNoSideEffectOp(int op) { return code::GetOpcodeInfo(op).flag_ & code::kNoSideEffect; }
bool Utils::IsLoadOp(int op) { return code::GetOpcodeInfo(op).flag_ & code::kLoad; }
bool Utils::IsMsUnsupport(int op) { return code::GetOpcodeInfo(op).flag_ & code::kMsUnsupport; }
const std::string &Utils::GetOpName(int op) { return code::GetOpcodeInfo(op).name_; }

void Utils::PyBuiltinPrint(PyObject *str) {
  static _PyCFunctionFastWithKeywords pyprint = nullptr;
  if (!pyprint) {
    PyObject *p = PyDict_GetItemString(PyEval_GetBuiltins(), "print");
    MS_EXCEPTION_IF_CHECK_FAIL(p && PyCFunction_Check(p), "can't get python 'print' function");
    pyprint = (_PyCFunctionFastWithKeywords)PyCFunction_GET_FUNCTION(p);
  }
  pyprint(nullptr, &str, 1, nullptr);
  if (PyErr_Occurred()) {
    PyErr_Print();
    PyErr_Clear();
  }
}

void Utils::DisFuncObject(PyObject *func) {
  if (func == nullptr) {
    GRAGH_JIT_LOG_F("(nil)\n");
    return;
  }
  auto dis = py::module::import("dis").attr("dis");
  // py::print("*** Dump ByteCode After CodeGen on [", py::cast<py::object>(func), "] ***");
  PY_PRINT_F("*** Dump ByteCode After CodeGen on [%A] ***", func);
  auto args = PyTuple_Pack(1, func);
  Py_XDECREF(PyObject_Call(dis.ptr(), args, NULL));
  Py_DECREF(args);
  if (PyErr_Occurred()) {
    PyErr_Print();
  }
}

}  // namespace graph
}  // namespace jit
}  // namespace mindspore
