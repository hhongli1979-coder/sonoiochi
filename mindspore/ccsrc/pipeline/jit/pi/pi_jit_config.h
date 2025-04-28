/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_PI_JIT_CONFIG_H
#define MINDSPORE_PI_JIT_CONFIG_H
#include <string>
#include "pybind11/pybind11.h"

namespace mindspore {

namespace py = pybind11;

namespace pijit {

#define FOREACH_CONFIG_ENUM(config_element)                                                                  \
  /* config of debug */                                                                                      \
  config_element(LOCAL, bool, print_after_all, false, "enable debug log of pijit analysis");                 \
  config_element(LOCAL, bool, print_cfg, false, "enable debug log of pijit analysis");                       \
  config_element(LOCAL, bool, compile_with_try, true, "enable fallback to python if compiler has error");    \
  /* config of feature */                                                                                    \
  config_element(LOCAL, bool, loop_unrolling, true, "enable loop unrolling");                                \
  config_element(LOCAL, bool, skip_exception, false, "disable exception trace");                             \
  config_element(LOCAL, bool, expand_graph_input, true, "flatten the container of inputs");                  \
  config_element(LOCAL, bool, expand_graph_output, true, "flatten the container of outputs");                \
  config_element(LOCAL, bool, recapture_loop_body, false, "enable loop body capture");                       \
  config_element(LOCAL, bool, subgraph_break_opt, true, "enable subgraph break optimize");                   \
  config_element(LOCAL, int, _symbolic, 0, "detect dynamic attribute and transform to graph input");         \
  config_element(GLOBAL, int, relax_guard_level, 0, "skip guard check if multiple success, in development"); \
  config_element(GLOBAL, bool, infer_only, true, "disable auto grad in pijit");

#define GLOBAL static
#define LOCAL

class JitConfig {
 private:
  struct Internal {};
  explicit JitConfig(Internal);

  template <typename T>
  static void Cast(const py::handle &h, T *p, const char *name) {
    *p = h.cast<T>();
  }
  static void Cast(const py::handle &h, bool *p, const char *name) { *p = (h.ptr() == Py_True); }
  static void Cast(const py::handle &h, std::string *p, const char *name);

 public:
  static JitConfig *Default();

  JitConfig() = default;
  explicit JitConfig(const py::handle &map) : JitConfig(*Default()) { this->UpdateLocal(map); }
  // only update local config
  void UpdateLocal(const py::handle &map);
  // update local and static config
  void UpdateAll(const py::handle &map);

#define CONFIG_ELEMENT(scope, T, name, ...)                  \
  CONFIG_ELEMENT_GETTER_##scope(T, name);                    \
  scope void set_##name(const T &value) { name##_ = value; } \
  scope void set_##name(const py::handle &v) { Cast(v, &name##_, #name); }

#define CONFIG_ELEMENT_GETTER_LOCAL(T, name) \
  const T &name() const { return name##_; }  \
  T &name() { return name##_; }

#define CONFIG_ELEMENT_GETTER_GLOBAL(T, name) \
  static const T &name() { return name##_; }

  FOREACH_CONFIG_ENUM(CONFIG_ELEMENT)
#undef CONFIG_ELEMENT_GETTER_GLOBAL
#undef CONFIG_ELEMENT_GETTER_LOCAL
#undef CONFIG_ELEMENT

 private:
#define CONFIG_ELEMENT(scope, T, name, ...) scope T name##_
  FOREACH_CONFIG_ENUM(CONFIG_ELEMENT)
#undef CONFIG_ELEMENT
};

#undef GLOBAL
#undef LOCAL
#ifndef PIJIT_CONFIG_IMPL
#undef FOREACH_CONFIG_ENUM
#endif

}  // namespace pijit
}  // namespace mindspore

#endif
