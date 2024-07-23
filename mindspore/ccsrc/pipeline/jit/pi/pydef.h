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
#ifndef MINDSPORE_PI_JIT_PYDEF_H
#define MINDSPORE_PI_JIT_PYDEF_H

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include "pybind11/pybind11.h"

#define IS_PYTHON_3_10_PLUS (PY_VERSION_HEX >= 0x030A0000)
#define IS_PYTHON_3_11_PLUS (PY_VERSION_HEX >= 0x030B0000)

#ifndef _PyCode_NBYTES
#define _PyCode_NBYTES(co) (PyBytes_GET_SIZE(co->co_code))
#endif  // _PyCode_NBYTES

#ifndef _PyCode_CODE
#define _PyCode_CODE(co) (reinterpret_cast<_Py_CODEUNIT *>(PyBytes_AS_STRING(co->co_code)))
#endif  // _PyCode_CODE

#ifndef Py_NewRef
inline PyObject *_Py_NewRef(PyObject *op) {
  Py_INCREF(op);
  return op;
}
inline PyObject *_Py_XNewRef(PyObject *op) {
  Py_XINCREF(op);
  return op;
}
#define Py_NewRef(op) _Py_NewRef(op)
#define Py_XNewRef(op) _Py_XNewRef(op)
#endif  // Py_NewRef

#ifndef Py_IS_TYPE
#define Py_IS_TYPE(ob, type) Py_TYPE(ob) == type
#endif  // Py_IS_TYPE

#ifndef _Py_MAKECODEUNIT
#ifdef WORDS_BIGENDIAN
#define _Py_MAKECODEUNIT(opcode, oparg) (((opcode) << 8) | (oparg))
#else
#define _Py_MAKECODEUNIT(opcode, oparg) ((opcode) | ((oparg) << 8))
#endif
#endif  // _Py_MAKECODEUNIT

#if (PY_MAJOR_VERSION == 3) && (PY_MINOR_VERSION < 9)

extern "C" {
typedef PyObject *(*_PyFrameEvalFunction)(PyFrameObject *, int);
void _PyInterpreterState_SetEvalFrameFunc(PyInterpreterState *state, _PyFrameEvalFunction eval_frame_function);
_PyFrameEvalFunction _PyInterpreterState_GetEvalFrameFunc(PyInterpreterState *state);
}

inline PyObject *_PyEval_EvalFrameDefault(PyThreadState *state, PyFrameObject *f, int exc) {
  return _PyEval_EvalFrameDefault(f, exc);
}

inline PyObject *PyObject_Vectorcall(PyObject *func, PyObject *const *stack, Py_ssize_t nargs, PyObject *kwnames) {
#if PY_MINOR_VERSION == 7
  return _PyObject_FastCallKeywords(func, stack, nargs, kwnames);
#else
  return _PyObject_Vectorcall(func, stack, nargs, kwnames);
#endif
}
#endif

inline auto GetCodeLineTable(PyCodeObject *co) {
#if (PY_MAJOR_VERSION == 3) && (PY_MINOR_VERSION < 10)
  return co->co_lnotab;
#else
  return co->co_linetable;
#endif
}

inline auto GetCodePositionOnlyArgCount(PyCodeObject *co) {
#if (PY_MAJOR_VERSION == 3) && (PY_MINOR_VERSION > 7)
  return co->co_posonlyargcount;
#else
  return 0;
#endif
}

inline auto GetCodeArgCount(PyCodeObject *co, bool *has_var_args = nullptr, bool *has_kw_var_args = nullptr) {
  bool va = co->co_flags & CO_VARARGS;
  bool kw_va = co->co_flags & CO_VARKEYWORDS;
  has_var_args ? (void)(*has_var_args = va) : (void)0;
  has_kw_var_args ? (void)(*has_kw_var_args = kw_va) : (void)0;
  return co->co_argcount + co->co_kwonlyargcount + va + kw_va;
}

#if IS_PYTHON_3_11_PLUS

inline PyCodeObject *PyCode_New(int argcount, int kwonlyargcount, int nlocals, int stacksize, int flags, PyObject *code,
                                PyObject *consts, PyObject *names, PyObject *varnames, PyObject *freevars,
                                PyObject *cellvars, PyObject *filename, PyObject *name, int firstlineno,
                                PyObject *line_table) {
  PyObject *qualname = nullptr;
  PyObject *exception_table = nullptr;
  return PyCode_New(argcount, kwonlyargcount, nlocals, stacksize, flags, code, consts, names, varnames, freevars,
                    cellvars, filename, name, qualname, firstlineno, line_table, exception_table);
}

inline auto PyCode_GetNCellvars(PyCodeObject *co) { return co->co_ncellvars; }
inline auto PyCode_GetNFreevars(PyCodeObject *co) { return co->co_nfreevars; }
inline auto PyCode_GetFastLocalSize(PyCodeObject *co) { return co->co_nlocalsplus; }
inline PyObject *PyCode_GetFastLocalNames(PyCodeObject *co) { return Py_NewRef(co->co_localsplusnames); }

extern "C" {
// borrowed reference
PyCodeObject *EvalFrameGetCode(_PyInterpreterFrame *f);
PyObject *EvalFrameGetGlobals(_PyInterpreterFrame *f);
PyObject *EvalFrameGetBuiltins(_PyInterpreterFrame *f);
_PyInterpreterFrame *GetEvalFrame(PyFrameObject *f);

PyObject **EvalFrameGetFastLocals(_PyInterpreterFrame *f);
_PyInterpreterFrame *EvalFramePushAndInit(PyThreadState *, PyFunctionObject *, PyObject *locals);
void EvalFrameClearAndPop(PyThreadState *, _PyInterpreterFrame *);

// new reference, return a new function object of this frame but no defaults, kwdefaults, annotation, doc
PyFunctionObject *EvalFrameGetFunction(_PyInterpreterFrame *f);
// new reference, return dict
PyObject *EvalFrameGetLocals(_PyInterpreterFrame *f);
}

// new reference, return tuple[CellType]
inline PyObject *EvalFrameGetFreevars(_PyInterpreterFrame *f) {
  auto func = EvalFrameGetFunction(f);
  Py_DECREF(func);  // frame has reference
  return Py_NewRef(func->func_closure);
}
using EvalFrameObject = _PyInterpreterFrame;

#else

inline auto PyCode_GetNCellvars(PyCodeObject *co) { return PyTuple_GET_SIZE(co->co_cellvars); }
inline auto PyCode_GetNFreevars(PyCodeObject *co) { return PyTuple_GET_SIZE(co->co_freevars); }
inline auto PyCode_GetFastLocalSize(PyCodeObject *co) {
  return co->co_nlocals + PyTuple_GET_SIZE(co->co_cellvars) + PyTuple_GET_SIZE(co->co_freevars);
}

// new reference
inline PyObject *PyCode_GetCode(PyCodeObject *co) { return Py_NewRef(co->co_code); }
inline PyObject *PyCode_GetVarnames(PyCodeObject *co) { return Py_NewRef(co->co_varnames); }
inline PyObject *PyCode_GetCellvars(PyCodeObject *co) { return Py_NewRef(co->co_cellvars); }
inline PyObject *PyCode_GetFreevars(PyCodeObject *co) { return Py_NewRef(co->co_freevars); }
inline PyObject *PyCode_GetFastLocalNames(PyCodeObject *co) {
  PyObject *tmp = PySequence_Concat(co->co_cellvars, co->co_freevars);
  PyObject *res = tmp ? PySequence_Concat(co->co_varnames, tmp) : nullptr;
  Py_XDECREF(tmp);
  return res;
}

// borrowed reference
inline PyCodeObject *EvalFrameGetCode(PyFrameObject *f) { return f->f_code; }
inline PyObject *EvalFrameGetGlobals(PyFrameObject *f) { return f->f_globals; }
inline PyObject *EvalFrameGetBuiltins(PyFrameObject *f) { return f->f_builtins; }
inline PyFrameObject *GetEvalFrame(PyFrameObject *f) { return f; }

inline PyObject **EvalFrameGetFastLocals(PyFrameObject *f) { return f->f_localsplus; }
inline PyFrameObject *EvalFramePushAndInit(PyThreadState *ts, PyFunctionObject *func, PyObject *locals) {
  return PyFrame_New(ts, reinterpret_cast<PyCodeObject *>(func->func_code), func->func_globals, locals);
}
inline void EvalFrameClearAndPop(PyThreadState *, PyFrameObject *f) { Py_DECREF(f); }

// new reference, return a new function object of this frame but no defaults, kwdefaults, annotation, doc
PyFunctionObject *EvalFrameGetFunction(PyFrameObject *f);
// new reference, return dict
PyObject *EvalFrameGetLocals(PyFrameObject *f);
// new reference, return tuple[CellType]
PyObject *EvalFrameGetFreevars(PyFrameObject *f);

using EvalFrameObject = PyFrameObject;
#endif  // IS_PYTHON_3_11_PLUS

namespace mindspore {
namespace pijit {

namespace py = pybind11;

// new reference, return tuple[list, tuple|None, dict|None], a tuple contains args, vargs, kw_vargs
PyObject *EvalFrameGetArgs(EvalFrameObject *f);
// helper function for eval new code use old frame locals and globals
PyObject *EvalNewCode(PyThreadState *, PyCodeObject *new_co, EvalFrameObject *old_f);

class PyFrameWrapper {
 public:
  PyFrameWrapper() : frame_(nullptr) {}
  explicit PyFrameWrapper(const EvalFrameObject *f) : frame_(const_cast<EvalFrameObject *>(f)) {}
  // copy the function
  py::object GetFunction() const {
    PyFunctionObject *op = EvalFrameGetFunction(frame_);
    PyObject *ref = reinterpret_cast<PyObject *>(op);
    return py::reinterpret_steal<py::object>(ref);
  }
  // copy the free variables
  py::tuple FreeVars() const {
    PyObject *ref = EvalFrameGetFreevars(frame_);
    return py::reinterpret_steal<py::tuple>(ref);
  }
  // copy the locals dict
  py::dict Locals() const {
    PyObject *ref = EvalFrameGetLocals(frame_);
    return py::reinterpret_steal<py::dict>(ref);
  }
  // copy the arguments
  py::tuple PackArgs() const {
    PyObject *ref = EvalFrameGetArgs(frame_);
    return py::reinterpret_steal<py::tuple>(ref);
  }
  // wrapper code
  py::object GetCode() const {
    PyCodeObject *op = EvalFrameGetCode(frame_);
    PyObject *ref = reinterpret_cast<PyObject *>(op);
    return py::reinterpret_borrow<py::object>(ref);
  }
  py::object Globals() const {
    PyObject *ref = EvalFrameGetGlobals(frame_);
    return py::reinterpret_borrow<py::object>(ref);
  }
  py::object Builtins() const {
    PyObject *ref = EvalFrameGetBuiltins(frame_);
    return py::reinterpret_borrow<py::object>(ref);
  }
  EvalFrameObject *frame() const { return frame_; }
  PyCodeObject *Code() const { return EvalFrameGetCode(frame_); }

  /**
   * Layout of fast locals:
   * Python3.10 and lower:
   * | -- locals(empty if it's cell) -- | -- cells -- | -- frees -- |
   * Cells and frees build at frame producing
   *
   * Python3.11 and higher:
   * | -- locals(and cell arg) -- | -- cells(other) -- | -- frees -- |
   * Cells and fress is empty at the begin of eval frame.
   * Frame is incomplete and no PyFrameObject until executed the first instruction
   */
  PyObject **FastLocal() const { return EvalFrameGetFastLocals(frame_); }
  int FastLocalSize() const { return PyCode_GetFastLocalSize(Code()); }

 private:
  EvalFrameObject *frame_;
};

}  // namespace pijit
}  // namespace mindspore

#endif
