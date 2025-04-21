/**
 * Copyright 2023-2025 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_RECOMPUTE_H_
#define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_RECOMPUTE_H_

#include <vector>
#include <unordered_map>
#include <utility>

#include "base/base.h"
#include "frontend/optimizer/optimizer.h"
#include "frontend/optimizer/anf_visitor.h"
#include "ir/manager.h"

namespace mindspore {
namespace opt {
namespace irpass {
class RemoveNotRecomputeNode : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &opt, const AnfNodePtr &node) override;
  AnfNodePtr CreateNewCallerForHandledKGraph(const FuncGraphManagerPtr &manager, const FuncGraphPtr &fg,
                                             const CNodePtr &k_fg_caller, bool has_bprop_getter);
  static AnfNodePtr CreateNewKGraphCaller(const FuncGraphPtr &fg, const CNodePtr &k_fg_caller,
                                          const CNodePtr &primal_fg_caller, int64_t not_recompute_count);
  static void UpdateForwardResult(const FuncGraphManagerPtr &manager, const AnfNodePtr &primal_fg_caller);
  static std::pair<FuncGraphPtr, AnfNodePtr> GetNotRecomputeKGraphAndPrimalCNode(const AnfNodePtr &node);
  static AnfNodePtr GetPrimalCNode(const FuncGraphPtr &cnode_k_fg);
  bool IsMatch(const CNodePtr &k_fg_caller);
  void Reset();

 private:
  FuncGraphPtr k_fg_{nullptr};
  FuncGraphPtr primal_fg_{nullptr};
};

class Recomputation {
 public:
  Recomputation() = default;
  virtual ~Recomputation() = default;
  bool operator()(const FuncGraphPtr &root, const OptimizerPtr &opt);

 private:
  void AddDependNodes(const FuncGraphManagerPtr &manager, const FuncGraphPtr &fg, const CNodePtr &k_fg_caller_cnode);
  CNodePtr MoveKCallerToBprop(const FuncGraphManagerPtr &manager, const FuncGraphPtr &bprop_fg, const CNodePtr &node,
                              const AnfNodePtr &depend_nodes,
                              std::unordered_map<CNodePtr, CNodePtr> *origin_to_new_nodes);
  void CopyOriginalInputs(const FuncGraphPtr &bprop_fg, const CNodePtr &node, const AnfNodePtr &depend_nodes,
                          std::vector<AnfNodePtr> *new_inputs);

  mindspore::HashMap<FuncGraphPtr, AnfNodePtr> bprop_to_umonad_fv_;
  mindspore::HashMap<FuncGraphPtr, AnfNodePtr> bprop_to_iomonad_fv_;
};
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_RECOMPUTE_H_
