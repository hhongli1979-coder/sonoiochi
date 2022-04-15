/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "common/graph_kernel/csr_atomic_add.h"
#include <memory>
#include "base/core_ops.h"
#include "ir/tensor.h"
#include "include/common/utils/utils.h"
#include "kernel/kernel.h"
#include "kernel/common_utils.h"
#include "common/graph_kernel/graph_kernel_helper.h"
#include "backend/common/session/kernel_graph.h"

namespace mindspore::graphkernel {
class ReduceSumCsrChecker : public AtomicAddChecker {
 public:
  explicit ReduceSumCsrChecker(const PrimitivePtr &target) { target_type_ = target; }

 protected:
  bool CanActivateAtomicAdd(const AnfNodePtr &node) override {
    bool has_csr = false;
    auto cnode = node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(cnode);
    auto func_graph = common::AnfAlgo::GetCNodeFuncGraphPtr(cnode);
    MS_EXCEPTION_IF_NULL(func_graph);
    for (auto n: func_graph->nodes()) {
      if (n->isa<CNode>() && sparse_op_set.count(AnfUtils::GetCNodeName(n)) > 0) {
        has_csr = true;
        break;
      }
    }
    return has_csr && FindCandidate(node);
  }
};

bool CsrAtomicAdd::Run(const FuncGraphPtr &func_graph) {
  auto kernel_graph = std::dynamic_pointer_cast<session::KernelGraph>(func_graph);
  MS_EXCEPTION_IF_NULL(kernel_graph);
  auto mng = kernel_graph->manager();
  if (mng == nullptr) {
    mng = Manage(kernel_graph, true);
    kernel_graph->set_manager(mng);
  }

  bool changed = false;
  std::shared_ptr<AtomicAddChecker> csr_reduce_sum_checker =
    std::make_shared<TargetAtomicAddChecker>(prim::kPrimCSRReduceSum);
  MS_EXCEPTION_IF_NULL(csr_reduce_sum_checker);
  std::shared_ptr<AtomicAddChecker> reduce_sum_csr_checker =
    std::make_shared<ReduceSumCsrChecker>(prim::kPrimReduceSum);
  MS_EXCEPTION_IF_NULL(reduce_sum_csr_checker);

  auto topo_nodes = TopoSort(kernel_graph->get_return());
  for (const auto &node : topo_nodes) {
    std::vector<AtomicAddInfo> atomic_add_infos;
    if (csr_reduce_sum_checker->Check(node)) {
      atomic_add_infos = csr_reduce_sum_checker->GetAtomicAddInfo();
    } else if (reduce_sum_csr_checker->Check(node)) {
      atomic_add_infos = reduce_sum_csr_checker->GetAtomicAddInfo();
    }
    if (!atomic_add_infos.empty()) {
      InsertAtomicClean(kernel_graph, node, atomic_add_infos, mng);
      changed = true;
    }
  }

  if (changed) {
    mng->RemoveRoots();
    mng->KeepRoots({func_graph});
  }

  return changed;
}
}  // namespace mindspore::graphkernel
