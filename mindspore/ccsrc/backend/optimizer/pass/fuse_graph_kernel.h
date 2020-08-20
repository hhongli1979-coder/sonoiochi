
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
#ifndef MINDSPORE_CCSRC_PRE_ACTIVATE_PASS_FUSE_GRAPH_KERNEL_H_
#define MINDSPORE_CCSRC_PRE_ACTIVATE_PASS_FUSE_GRAPH_KERNEL_H_

#include <set>
#include <string>
#include <vector>
#include <memory>
#include "backend/optimizer/common/optimizer.h"
#include "backend/optimizer/pass/fuse_base.h"
#include "backend/session/kernel_graph.h"
namespace mindspore {
namespace opt {
class FuseGraphKernel : public FuseBase {
 public:
  FuseGraphKernel(std::shared_ptr<session::KernelGraph> kernel_graph, FUSE_PHASE fuse_phase)
      : FuseBase(kernel_graph, fuse_phase) {}
  ~FuseGraphKernel() = default;

 protected:
  void Init() override;
  bool IsForwardFused(const AnfNodePtr &node) override;
  bool IsBackwardFused(const AnfNodePtr &node) override;
  std::vector<CNodePtr> GetToDoList() override;
  void FuseNodes(const std::vector<AnfNodePtr> &fuse_nodes) override;

 private:
  bool IsGraphKernelFuseGraphKernel(const FuseGraphKernelInfo *cur_graph_kernel_info);
  bool IsGraphKernelFuseBasic(const AnfNodePtr &node);
  bool IsFused(const AnfNodePtr &node);
  AnfNodePtrList EliminateMakeTuple(const FuncGraphPtr &fg);
  AnfNodePtrList GetExpandOuts(const AnfNodePtrList &outs);

 private:
  std::vector<PrimitivePtr> fusable_basic_ops_;
  std::set<std::string> graph_kernel_black_list_;
};
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PRE_ACTIVATE_PASS_FUSE_GRAPH_KERNEL_H_
