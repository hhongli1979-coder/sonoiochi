/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "kernel/akg/cce/akgccekernelbuild.h"
#include <vector>
#include <memory>
#include <string>
#include <utility>
#include "ir/func_graph.h"
#include "kernel/kernel.h"
#include "kernel/akg/akgkernelbuild.h"
#include "kernel/common_utils.h"
#include "session/anf_runtime_algorithm.h"

namespace mindspore {
namespace kernel {

bool AkgCceKernelParallelBuild(const std::vector<AnfNodePtr>& anf_nodes) {
  std::vector<std::pair<AkgKernelBuild, AnfNodePtr>> json_and_node;
  for (const auto& anf_node : anf_nodes) {
    MS_EXCEPTION_IF_NULL(anf_node);
    AkgKernelBuild akg_kernel_build;
    KernelPackPtr kernel_pack = nullptr;
    auto cnode = anf_node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(cnode);
    if (AnfAlgo::IsCompositeKernel(cnode)) {
      auto func_graph = AnfAlgo::GetCNodeFuncGraphPtr(cnode);
      auto mng = func_graph->manager();
      if (mng == nullptr) {
        mng = Manage(func_graph, false);
        func_graph->set_manager(mng);
      }
      MS_EXCEPTION_IF_NULL(func_graph);
      std::vector<AnfNodePtr> node_list;
      std::vector<AnfNodePtr> input_list;
      std::vector<AnfNodePtr> output_list;
      std::string op_name = AnfAlgo::GetCNodeName(anf_node);
      MS_LOG(INFO) << "Akg start compile composite op[" << op_name << "]";
      GetValidKernelNodes(func_graph, &node_list, &input_list, &output_list);
      if (!akg_kernel_build.CollectFusedJson(node_list, input_list, output_list)) {
        MS_EXCEPTION(UnknownError) << "Akg build failed composite op[" << op_name << "].";
      }
    } else {
      if (!akg_kernel_build.CollectJson(anf_node)) {
        MS_EXCEPTION(UnknownError) << "Akg build failed op[" << AnfAlgo::GetCNodeName(anf_node) << "].";
      }
    }
    json_and_node.push_back({akg_kernel_build, anf_node});
  }

  if (json_and_node.empty()) {
    MS_LOG(DEBUG) << "There is no kernel needed to be compiled.";
    return true;
  }

  return AkgOpParallelBuild(json_and_node);
}
}  // namespace kernel
}  // namespace mindspore
