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
#include "plugin/device/ascend/optimizer/enhancer/backend_recompute.h"
#include <memory>
#include <vector>
#include <map>
#include "backend/common/recompute/recompute.h"
#include "include/common/utils/recompute_helper.h"
#include "plugin/device/ascend/kernel/tbe/tbe_kernel_compile.h"
#include "mindspore/core/utils/ms_context.h"

namespace mindspore {
namespace opt {
bool BackendRecompute::Run(const FuncGraphPtr &func_graph) {
  MS_EXCEPTION_IF_NULL(func_graph);
  auto kernel_graph = func_graph->cast<KernelGraphPtr>();
  MS_EXCEPTION_IF_NULL(kernel_graph);
  if (MsContext::GetInstance()->get_param<bool>(MS_CTX_ENABLE_AUTO_RECOMPUTE)) {
    auto_recompute::RecomputeV2 recompute;
    // choose recompute node
    recompute.Run(kernel_graph);
    auto fusion_nodes_map = InsertCommonRecomputedNodes(kernel_graph);
    auto &build_manager = kernel::ascend::TbeKernelCompileManager::GetInstance();
    for (auto iter : fusion_nodes_map) {
      auto duplicate_node = iter.first;
      auto origin_node = iter.second;
      auto duplicate_name = duplicate_node->fullname_with_scope();
      auto origin_name = origin_node->fullname_with_scope();
      build_manager.ReuseJsonNameForDuplicateNode(origin_name, duplicate_name);
    }
    kernel_graph->SetExecOrderByDefault();
  }
  return true;
}
}  // namespace opt
}  // namespace mindspore
