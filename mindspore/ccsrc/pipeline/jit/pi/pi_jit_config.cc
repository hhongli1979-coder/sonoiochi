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
#define PIJIT_CONFIG_IMPL
#include "pipeline/jit/pi/pi_jit_config.h"
#include "pipeline/jit/pi/capture_context.h"

namespace mindspore {
namespace pijit {

#define CONFIG_DECLARE_GLOBAL(T, name) T JitConfig::name##_;
#define CONFIG_DECLARE_LOCAL(T, name)
#define CONFIG_ELEMENT(scope, T, name, ...) CONFIG_DECLARE_##scope(T, name)

FOREACH_CONFIG_ENUM(CONFIG_ELEMENT)
#undef CONFIG_ELEMENT
#undef CONFIG_DECLARE_LOCAL
#undef CONFIG_DECLARE_GLOBAL

#define CONFIG_UPDATE(name)                                                                 \
  h = py::reinterpret_steal<py::object>(PyObject_GetItem(map.ptr(), py::str(#name).ptr())); \
  h.ptr() == nullptr ? PyErr_Clear() : set_##name(h);

#define CONFIG_ELEMENT(scope, T, name, ...) CONFIG_UPDATE_##scope(name)

void JitConfig::UpdateLocal(const py::handle &map) {
  py::object h;
#define CONFIG_UPDATE_GLOBAL(name)
#define CONFIG_UPDATE_LOCAL(name) CONFIG_UPDATE(name)

  FOREACH_CONFIG_ENUM(CONFIG_ELEMENT);
#undef CONFIG_UPDATE_GLOBAL
#undef CONFIG_UPDATE_LOCAL
}
void JitConfig::UpdateAll(const py::handle &map) {
  UpdateLocal(map);
  py::object h;
#define CONFIG_UPDATE_GLOBAL(name) CONFIG_UPDATE(name)
#define CONFIG_UPDATE_LOCAL(name)

  FOREACH_CONFIG_ENUM(CONFIG_ELEMENT);
#undef CONFIG_UPDATE_GLOBAL
#undef CONFIG_UPDATE_LOCAL

  h = py::reinterpret_steal<py::object>(PyObject_GetItem(map.ptr(), py::str("allowed_inline_modules").ptr()));
  if (h.ptr() == nullptr) {
    PyErr_Clear();
  } else {
    for (const auto &i : py::iter(h)) {
      const char *name;
      if (PyUnicode_Check(i.ptr())) {
        name = PyUnicode_AsUTF8(i.ptr());
      } else if (PyModule_Check(i.ptr())) {
        name = PyModule_GetName(i.ptr());
      } else {
        continue;
      }
      if (name == nullptr) {
        PyErr_Clear();
        continue;
      }
      CaptureContext::GetInstance()->AddKnownModule(name);
    }
  }
}
#undef CONFIG_ELEMENT
#undef CONFIG_UPDATE

JitConfig::JitConfig(JitConfig::Internal) {
#define CONFIG_ELEMENT(scope, T, name, init, ...) name##_ = init;
  FOREACH_CONFIG_ENUM(CONFIG_ELEMENT);
#undef CONFIG_ELEMENT

  CaptureContext::GetInstance()->AddKnownModule("mindspore");
}

JitConfig *JitConfig::Default() {
  static JitConfig instance{JitConfig::Internal()};
  return &instance;
}

void JitConfig::Cast(const py::handle &h, std::string *p, const char *name) {
  if (h.ptr() == nullptr || !PyUnicode_Check(h.ptr())) {
    throw py::type_error("The config '" + std::string(name) + "' of pijit must be str");
  }
  *p = PyUnicode_AsUTF8(h.ptr());
}

}  // namespace pijit

void update_pijit_default_config(const py::kwargs &conf) {
  pijit::JitConfig::Default()->UpdateAll(conf);
  // pijit::GraphJitConfig::ApplyAutoJitCell();
}

}  // namespace mindspore
