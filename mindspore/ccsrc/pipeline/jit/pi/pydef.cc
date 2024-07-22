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
#include "pipeline/jit/pi/pydef.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace pijit {

static PyFunctionObject *FunctionNew(PyFunctionObject *old_func, PyCodeObject *new_code) {
  PyObject *tmp = reinterpret_cast<PyObject *>(new_code);
  tmp = PyFunction_New(tmp, old_func->func_globals);
  PyFunctionObject *op = reinterpret_cast<PyFunctionObject *>(tmp);
  if (op == nullptr) {
    throw py::error_already_set();
  }
  Py_INCREF(old_func->func_qualname);
  Py_XSETREF(op->func_qualname, old_func->func_qualname);
  Py_XINCREF(old_func->func_defaults);
  Py_XSETREF(op->func_defaults, old_func->func_defaults);
  Py_XINCREF(old_func->func_kwdefaults);
  Py_XSETREF(op->func_kwdefaults, old_func->func_kwdefaults);
  Py_XINCREF(old_func->func_closure);
  Py_XSETREF(op->func_closure, old_func->func_closure);
  Py_XINCREF(old_func->func_annotations);
  Py_XSETREF(op->func_annotations, old_func->func_annotations);
  Py_INCREF(old_func->func_doc);
  Py_XSETREF(op->func_doc, old_func->func_doc);
#if IS_PYTHON_3_11_PLUS
  op->func_version = old_func->func_version;
#endif
  return op;
}

PyObject *EvalNewCode(PyThreadState *ts, PyCodeObject *new_co, EvalFrameObject *old_f) {
  if (new_co == nullptr) {
    return _PyEval_EvalFrameDefault(ts, old_f, 0);
  }
  PyCodeObject *old_co = EvalFrameGetCode(old_f);
  if (old_co->co_flags & (CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR)) {
    MS_LOG(INTERNAL_EXCEPTION) << "unsupported code evaluator";
  }
  PyFunctionObject *old_func = EvalFrameGetFunction(old_f);
  PyFunctionObject *func = FunctionNew(old_func, new_co);
  Py_DECREF(old_func);
  EvalFrameObject *new_f = EvalFramePushAndInit(ts, func, nullptr);
  Py_DECREF(func);

  PyObject **new_fast = EvalFrameGetFastLocals(new_f);
  PyObject **old_fast = EvalFrameGetFastLocals(old_f);
  int new_size = PyCode_GetFastLocalSize(new_co);
  int old_size = PyCode_GetFastLocalSize(old_co);

  int argc = GetCodeArgCount(old_co);
  MS_EXCEPTION_IF_CHECK_FAIL(argc == GetCodeArgCount(new_co), "error code arguments, check new code");

  for (int i = 0; i < argc; ++i) {
    Py_XINCREF(old_fast[i]);
    new_fast[i] = old_fast[i];
  }
  int i = old_size;
  int j = new_size;
  for (; i > old_co->co_nlocals && j > new_co->co_nlocals; --i, --j) {
    PyObject *value = old_fast[i - 1];
    Py_XINCREF(value);
    new_fast[j - 1] = value;
  }
  MS_EXCEPTION_IF_CHECK_FAIL(i == old_co->co_nlocals && j == new_co->co_nlocals, "error cell and free variable");

  PyObject *retval = _PyEval_EvalFrameDefault(ts, new_f, 0);
  EvalFrameClearAndPop(ts, new_f);
  return retval;
}

static PyObject *EvalFrameGetArgsHelper(PyCodeObject *co, PyObject **fast, bool check_nullptr) {
  PyObject *ret = PyTuple_New(3);
  if (ret == nullptr) {
    return nullptr;
  }
  int argc = co->co_argcount + co->co_kwonlyargcount;
  PyObject *args = PyList_New(argc);
  if (args == nullptr) {
    Py_DECREF(ret);
    return nullptr;
  }

  // set values
  PyObject *value;
  for (int i = 0; i < argc; i++) {
    if (check_nullptr) {
      Py_XINCREF(fast[i]);
    } else {
      Py_INCREF(fast[i]);
    }
    PyList_SET_ITEM(args, i, fast[i]);
  }
  PyTuple_SET_ITEM(ret, 0, args);
  value = (co->co_flags & CO_VARARGS) ? fast[argc++] : Py_None;
  Py_INCREF(value);
  PyTuple_SET_ITEM(ret, 1, value);
  value = (co->co_flags & CO_VARKEYWORDS) ? fast[argc++] : Py_None;
  Py_INCREF(value);
  PyTuple_SET_ITEM(ret, 2, value);
  return ret;
}

PyObject *EvalFrameGetArgs(EvalFrameObject *f) {
  // CHECK f->lasti <= 0, code is execute, args maybe changed;
  PyCodeObject *co = EvalFrameGetCode(f);
  PyObject *ret = EvalFrameGetArgsHelper(co, EvalFrameGetFastLocals(f), !IS_PYTHON_3_11_PLUS);
  if (ret == nullptr) {
    return nullptr;
  }

#if !IS_PYTHON_3_11_PLUS
  PyObject **fast = f->f_localsplus;
  Py_ssize_t ncells = PyTuple_GET_SIZE(co->co_cellvars);
  if (co->co_cell2arg == nullptr) {
    return ret;
  }
  PyObject *args = PyTuple_GET_ITEM(ret, 0);
  for (Py_ssize_t i = 0; i < ncells; ++i) {
    Py_ssize_t argi = co->co_cell2arg[i];
    if (argi != CO_CELL_NOT_AN_ARG) {
      PyObject *cell = fast[co->co_nlocals + i];
      PyObject *value = PyCell_GET(cell);
      MS_EXCEPTION_IF_CHECK_FAIL(value != nullptr && PyList_GET_ITEM(args, argi) == nullptr, "must be uninitialized");
      Py_INCREF(value);
      PyList_SET_ITEM(args, argi, value);
    }
  }
#endif
  return ret;
}

}  // namespace pijit
}  // namespace mindspore

#if !IS_PYTHON_3_11_PLUS

PyFunctionObject *EvalFrameGetFunction(PyFrameObject *f) {
  PyObject *tmp = reinterpret_cast<PyObject *>(f->f_code);
  tmp = PyFunction_New(tmp, f->f_globals);
  PyFunctionObject *new_func = reinterpret_cast<PyFunctionObject *>(tmp);
  if (new_func == nullptr) {
    return nullptr;
  }
  PyObject *closure = EvalFrameGetFreevars(f);
  Py_XSETREF(new_func->func_closure, closure);
  return new_func;
}

PyObject *EvalFrameGetFreevars(PyFrameObject *f) {
  Py_ssize_t size = PyTuple_GET_SIZE(f->f_code->co_freevars);
  PyObject *values = PyTuple_New(size);
  if (values == nullptr) {
    return nullptr;
  }
  Py_ssize_t offset = f->f_code->co_nlocals + PyTuple_GET_SIZE(f->f_code->co_cellvars);
  for (Py_ssize_t i = 0; i < size; ++i) {
    PyObject *o = f->f_localsplus[offset + i];
    Py_INCREF(o);
    PyTuple_SET_ITEM(values, i, o);
  }
  return values;
}

PyObject *EvalFrameGetLocals(PyFrameObject *f) {
  PyObject *locals = PyDict_New();
  if (locals == nullptr) {
    return nullptr;
  }
  PyObject **fast = f->f_localsplus;
  PyCodeObject *co = f->f_code;
  PyObject *map[] = {co->co_varnames, co->co_cellvars, co->co_freevars};
  Py_ssize_t size[] = {co->co_nlocals, PyTuple_GET_SIZE(co->co_cellvars), PyTuple_GET_SIZE(co->co_freevars)};
  PyObject *value;
  int err;

  Py_ssize_t j = 0;
  const int map_size = sizeof(map) / sizeof(map[0]);
  for (Py_ssize_t map_index = 0; map_index < map_size; ++map_index) {
    for (Py_ssize_t i = 0; i < size[map_index]; ++i, ++j) {
      value = map_index == 0 ? fast[j] : PyCell_GET(fast[j]);
      if (value == nullptr) {
        err = PyDict_DelItem(locals, PyTuple_GET_ITEM(map[map_index], i));
      } else {
        err = PyDict_SetItem(locals, PyTuple_GET_ITEM(map[map_index], i), value);
      }
      if (err) {
        PyErr_Clear();
      }
    }
  }
  return locals;
}

#endif
