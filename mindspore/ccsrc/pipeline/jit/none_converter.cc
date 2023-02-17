/**
 * This is the C++ adaptation and derivative work of Myia (https://github.com/mila-iqia/myia/).
 *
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

#include "pipeline/jit/none_converter.h"

#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include "ir/manager.h"
#include "pipeline/jit/static_analysis/prim.h"
#include "mindspore/ccsrc/plugin/device/cpu/kernel/pyexecute/py_execute_cpu_kernel.h"

namespace mindspore {
namespace none_converter {
AnfNodePtr NoneConvertPyExecute(const FuncGraphPtr &func_graph, const AnfNodePtr &node) {
  auto str_value = std::make_shared<StringImm>("None");
  auto script_node = NewValueNode(str_value);
  script_node->set_abstract(str_value->ToAbstract());

  auto empty_tuple = std::vector<ValuePtr>();
  auto empty_tuple_value = std::make_shared<ValueTuple>(empty_tuple);

  auto local_key_node = NewValueNode(empty_tuple_value);
  local_key_node->set_abstract(empty_tuple_value->ToAbstract());

  auto local_value_node = NewValueNode(empty_tuple_value);
  local_value_node->set_abstract(empty_tuple_value->ToAbstract());

  auto io = NewValueNode(kIOMonad);
  io->set_abstract(kIOMonad->ToAbstract());

  AnfNodePtr none_execute_node =
    func_graph->NewCNode({NewValueNode(prim::kPrimPyExecute), script_node, local_key_node, local_value_node, io});
  MS_LOG(DEBUG) << "none_execute_node:" << none_execute_node->DebugString();

  // New a fake Tensor output for none.
  ShapeVector shp{abstract::Shape::kShapeRankAny};
  BaseShapePtr shape = std::make_shared<abstract::Shape>(shp);
  AbstractBasePtr none_abs = std::make_shared<abstract::AbstractTensor>(kFloat32, shape);

  const auto &py_output = std::make_shared<kernel::PyExecuteOutputUserData>();
  py_output->obj = py::none();
  none_abs->set_user_data<kernel::PyExecuteOutputUserData>(py_output);

  none_execute_node->set_abstract(none_abs);
  none_execute_node->set_user_data<kernel::PyExecuteOutputUserData>(py_output);
  return none_execute_node;
}

bool OnlyUsedByRealKernel(const FuncGraphPtr &func_graph, const AnfNodePtr &node) {
  FuncGraphManagerPtr mgr = Manage(func_graph, false);
  MS_EXCEPTION_IF_NULL(mgr);
  auto users = mgr->node_users()[node];
  if (users.size() == 1) {
    for (const auto &user : users) {
      if (AnfUtils::IsRealKernel(user.first)) {
        MS_LOG(DEBUG) << "The none node only used by the real kernel: " << user.first->DebugString();
        return true;
      }
    }
  }
  return false;
}

void ValueNodeNoneConvert(const FuncGraphPtr &func_graph) {
  FuncGraphManagerPtr mgr = Manage(func_graph, false);
  MS_EXCEPTION_IF_NULL(mgr);
  auto nodes = TopoSort(func_graph->get_return());
  for (auto &node : nodes) {
    if (!IsValueNode<None>(node)) {
      continue;
    }
    // Only used by a real kernel, mean that has not the input of the real kernel.
    // Keep the input is ValueNode<None>, it will be eliminated by the backend.
    if (OnlyUsedByRealKernel(func_graph, node)) {
      continue;
    }
    auto none_py_execute = NoneConvertPyExecute(func_graph, node);
    mgr->Replace(node, none_py_execute);
  }
}

void NoneConvert(const FuncGraphPtr &func_graph) {
  static const auto support_fallback_runtime = (common::GetEnv("MS_DEV_ENABLE_FALLBACK_RUNTIME") != "0");
  if (!support_fallback_runtime) {
    return;
  }
  ValueNodeNoneConvert(func_graph);
  auto fg_used_total = func_graph->func_graphs_used_total();
  for (const auto &fg : fg_used_total) {
    ValueNodeNoneConvert(fg);
  }
}
}  // namespace none_converter
}  // namespace mindspore
