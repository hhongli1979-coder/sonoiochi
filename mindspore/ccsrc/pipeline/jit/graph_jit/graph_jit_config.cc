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
#include "pipeline/jit/graph_jit/graph_jit_config.h"
#include <string>
#include "utils/log_adapter.h"

namespace mindspore {
namespace jit {
namespace graph {
static bool CheckConfigBoolValue(const py::object &c, const std::string &key, bool default_value = false) {
  PyObject *value = PyDict_GetItemString(c.ptr(), key.c_str());
  if (value == nullptr) {
    return default_value;
  }
  return value == Py_True;
}

GraphJitConfig::GraphJitConfig(const py::object &c) {
  bool_conf[kReplaceNNCellByConstruct - kBoolConf] = CheckConfigBoolValue(c, "replace_nncell_by_construct");
  bool_conf[kPrintAfterAll - kBoolConf] = CheckConfigBoolValue(c, "print_after_all");
  bool_conf[kPrintTraceback - kBoolConf] = CheckConfigBoolValue(c, "print_tb");
  bool_conf[kPrintBB - kBoolConf] = CheckConfigBoolValue(c, "print_bb");
  bool_conf[kPrintCFG - kBoolConf] = CheckConfigBoolValue(c, "print_cfg");
  bool_conf[kPrintLastFrameIfBreakGraph - kBoolConf] = CheckConfigBoolValue(c, "print_last_frame_if_break_graph");
  bool_conf[kInterpretCapturedCode - kBoolConf] = CheckConfigBoolValue(c, "interpret_captured_code");
  bool_conf[kCompileWithoutCapture - kBoolConf] = CheckConfigBoolValue(c, "compile_without_capture");
  bool_conf[kNotInineAnyFunction - kBoolConf] = CheckConfigBoolValue(c, "not_inline_any_function");
  bool_conf[kDebugGraphBreakAtUnsupportedOperations - kBoolConf] =
    CheckConfigBoolValue(c, "graph_break_at_unsupported_operations", true);
  bool_conf[kEnableGuard - kBoolConf] = CheckConfigBoolValue(c, "enable_guard", true);
  bool_conf[kGuardSpecializeIntFloat - kBoolConf] = CheckConfigBoolValue(c, "specialize_int_float", true);
  bool_conf[kGuardSpecializeTensor - kBoolConf] = CheckConfigBoolValue(c, "specialize_tensor");
  bool_conf[kGuardSubRoutine - kBoolConf] = CheckConfigBoolValue(c, "guard_subroutine");
  bool_conf[kPrintGuard - kBoolConf] = CheckConfigBoolValue(c, "print_guard");
  bool_conf[kAutoCleanCache - kBoolConf] = CheckConfigBoolValue(c, "auto_clean_cache");
  bool_conf[kPruneCase - kBoolConf] = CheckConfigBoolValue(c, "prune_case", true);
  bool_conf[kLoopUnrolling - kBoolConf] = CheckConfigBoolValue(c, "loop_unrolling", true);
  bool_conf[kInferPrimitive - kBoolConf] = CheckConfigBoolValue(c, "infer_primitive", true);

  /*'EnableOptimizeForAttrItem' options must be ensure that multiple calls of the
   *__getattr__, __getitem__ function of the user-defined object do not affect the correctness.
   */
  bool_conf[kEnableOptimizeForAttrItem - kBoolConf] = CheckConfigBoolValue(c, "EnableOptimizeForAttrItem", true);

  int inline_depth = PyLong_AsLong(PyDict_GetItemString(c.ptr(), "MAX_INLINE_DEPTH"));
  if (PyErr_Occurred()) {
    PyErr_Clear();
    inline_depth = 8;
  }
  int prune_limit = PyLong_AsLong(PyDict_GetItemString(c.ptr(), "MAX_PRUNE_CASE"));
  if (PyErr_Occurred()) {
    PyErr_Clear();
    prune_limit = -1;
  }
  int max_loop_count = PyLong_AsLong(PyDict_GetItemString(c.ptr(), "MAX_LOOP_UNROLLING"));
  if (PyErr_Occurred()) {
    PyErr_Clear();
    max_loop_count = 100;
  }
  int primitive_mask = PyLong_AsLong(PyDict_GetItemString(c.ptr(), "INFER_PRIMITIVE_MASK"));
  if (PyErr_Occurred()) {
    PyErr_Clear();
    primitive_mask = 7;
  }
  int primitive_max = PyLong_AsLong(PyDict_GetItemString(c.ptr(), "INFER_PRIMITIVE_MAX"));
  if (PyErr_Occurred()) {
    PyErr_Clear();
    primitive_max = 0;
  }
  int_conf[kMaxInineDepth - kIntConf] = inline_depth < 0 ? 8 : inline_depth;
  int_conf[kMaxPruneCase - kIntConf] = prune_limit;
  int_conf[kMaxLoopUnrolling - kIntConf] = max_loop_count;
  int_conf[kInferPrimitiveMask - kIntConf] = primitive_mask;
  int_conf[kInferPrimitiveMax - kIntConf] = primitive_max;

  PyObject *l = PyDict_GetItemString(c.ptr(), "allowed_inline_modules");
  if (l && PyList_Check(l)) {
    auto &inline_module_list = set_conf[kAllowedInlineModules - kStrListConf];
    for (int i = Py_SIZE(l) - 1; i >= 0; i--) {
      const char *n = PyUnicode_AsUTF8(PyList_GET_ITEM(l, i));
      if (n) {
        inline_module_list.insert(n);
      }
    }
  }
  PyErr_Clear();
}
}  // namespace graph
}  // namespace jit
}  // namespace mindspore
