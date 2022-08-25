/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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
#include "common/graph_kernel/core/graph_kernel_cuda_graph.h"

#include <algorithm>
#include <set>
#include <utility>
#include <fstream>
#include <string>

#include "mindspore/core/ops/core_ops.h"
#include "ir/graph_utils.h"
#include "utils/anf_utils.h"
#include "common/graph_kernel/core/graph_kernel_callback.h"
#include "common/graph_kernel/core/graph_kernel_utils.h"
#include "common/graph_kernel/core/graph_builder.h"
#include "include/common/utils/anfalgo.h"

namespace mindspore::graphkernel {
void GraphKernelCudaGraph::Init(const FuncGraphPtr &func_graph) {
  nodes_ = TopoSort(func_graph->get_return());
  AnfNodePtr last_node = nullptr;
  std::vector<AnfNodePtr> temporary_node;
  for (size_t i = 0; i <= nodes_.size(); i++) {
    if (i == nodes_.size() || !common::AnfAlgo::IsGraphKernel(nodes_[i])) {
      if (temporary_node.size() > 0) {
        (void)kernel_list_.emplace_back(temporary_node);
        temporary_node.clear();
      }
    } else {
      (void)temporary_node.emplace_back(nodes_[i]);
    }
  }
}

void GraphKernelCudaGraph::SetCudaGraphKernelMod(const std::vector<AnfNodePtr> &kernel_nodes) {
  kernel_builder_->AkgSetCudaGraphKernelMod(kernel_nodes);
}

bool GraphKernelCudaGraph::Run(const FuncGraphPtr &func_graph) {
  auto mng = func_graph->manager();
  MS_EXCEPTION_IF_NULL(mng);
  Init(func_graph);
  bool changed = (kernel_list_.size() > 0);
  for (auto kernel_nodes : kernel_list_) {
    SetCudaGraphKernelMod(kernel_nodes);
    mng->RemoveRoots();
    mng->KeepRoots({func_graph});
  }
  return changed;
}
}  // namespace mindspore::graphkernel
