/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "pipeline/jit/parse/method_map.h"

#include <string>
#include <unordered_map>

#include "utils/log_adapter.h"

namespace mindspore {
namespace parse {

namespace {
struct ClassMethods {
  NamedPtr tag;
  py::object cls;

  std::unordered_map<std::string, FuncGraphPtr> methods;
  FuncGraphPtr GetCellMethod(const std::string &name) {
    if (methods.find(name) != methods.end()) {
      return methods[name];
    }
    auto py_name = py::str(name);
    if (!py::hasattr(cls, py_name)) {
      MS_LOG(INFO) << std::string(py::str(cls)) << "do not has method " << name;
      return nullptr;
    }
    auto obj = cls.attr(py_name);
    auto func_graph = parse::ConvertToFuncGraph(obj);
    if (func_graph == nullptr) {
      MS_LOG(ERROR) << "Fail to convert " << std::string(py::str(cls)) << " attr `" << name << "` to function graph.";
      return nullptr;
    }
    func_graph->debug_info()->set_name(tag->name() + "." + name);
    methods[name] = func_graph;
    parse::InsertCellInputsMixedPrecisionCast(func_graph);
    return func_graph;
  }
};

using CellMethodMap = std::unordered_map<NamedPtr, ClassMethods, NamedHasher, NamedEqual>;
static CellMethodMap s_cell_method_map;
}  // namespace

void AddCellClassToTrack(const NamedPtr &class_tag, py::object cell_class) {
  if (s_cell_method_map.find(class_tag) == s_cell_method_map.end()) {
    s_cell_method_map[class_tag] = ClassMethods({class_tag, cell_class});
  }
}

FuncGraphPtr GetCellMethod(const NamedPtr &class_tag, const std::string &name) {
  auto iter = s_cell_method_map.find(class_tag);
  if (iter == s_cell_method_map.end()) {
    MS_LOG(EXCEPTION) << "Fail to find class " << class_tag->ToString();
  }
  return iter->second.GetCellMethod(name);
}
void ClearCellMethodMap() { s_cell_method_map.clear(); }
}  // namespace parse
}  // namespace mindspore
