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

#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_ENHANCER_REPLACE_NODE_FOR_OVERFLOW_CHECK_H
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_ENHANCER_REPLACE_NODE_FOR_OVERFLOW_CHECK_H

#include <utility>

#include "backend/common/optimizer/optimizer.h"

namespace mindspore {
namespace opt {
class ReplaceNodeForOverflowCheck : public PatternProcessPass {
 public:
  explicit ReplaceNodeForOverflowCheck(bool multigraph = true)
      : PatternProcessPass("replace_node_for_overflow_check", multigraph) {}
  ~ReplaceNodeForOverflowCheck() override = default;

  const BaseRef DefinePattern() const override;
  const AnfNodePtr Process(const FuncGraphPtr &, const AnfNodePtr &, const EquivPtr &) const override;

 private:
  CNodePtr MakeDepend(const FuncGraphPtr &func_graph, const AnfNodePtr &origin, const AnfNodePtr &input) const;
  CNodePtr CreateNPUAllocStatus(const FuncGraphPtr &func_graph) const;
  CNodePtr CreateNPUClearStatus(const FuncGraphPtr &func_graph, const CNodePtr &npu_alloc_cnode) const;
  CNodePtr CreateNPUGetFloatStatus(const FuncGraphPtr &func_graph, CNodePtr npu_alloc_cnode) const;
  CNodePtr CreateAssign(const FuncGraphPtr &kernel_graph_ptr, const AnfNodePtr &specify_para,
                        const AnfNodePtr &node) const;
  CNodePtr CreateAssignAdd(const FuncGraphPtr &kernel_graph_ptr, const CNodePtr &npu_alloc_cnode,
                           const AnfNodePtr &specify_para) const;
  kernel::KernelBuildInfo::KernelBuildInfoBuilder CreateMngKernelBuilder(const std::vector<std::string> &formats,
                                                                         const std::vector<TypeId> &type_ids) const;
};
}  // namespace opt
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_ENHANCER_REPLACE_NODE_FOR_OVERFLOW_CHECK_H
