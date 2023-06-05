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

#ifndef MINDSPORE_CCSRC_BACKEND_COMMON_RECOMPUTE_H_
#define MINDSPORE_CCSRC_BACKEND_COMMON_RECOMPUTE_H_

#include <vector>
#include <set>
#include <string>
#include <iostream>
#include "ir/func_graph.h"
#include "ir/anf.h"
#include "mindspore/core/ops/core_ops.h"
#include "include/common/utils/utils.h"
#include "include/common//utils/anfalgo.h"
#include "backend/common/session/kernel_graph.h"
#include "recompute_node.h"

namespace mindspore {
namespace auto_recompute {
class BACKEND_EXPORT Recompute {
 private:
  void InitBasicInfo(const session::KernelGraph *graph);
  void InitNodeDependency();
  void MarkNotRecomputeNode();
  //
  size_t FindNextNode(std::set<size_t> &ckpt_set, std::set<size_t> &mark_set);
  size_t GetCkptSize(std::set<size_t> &ckpt_set);
  //
  size_t FindRange();
  bool DoRecompute(const KernelGraphPtr &kernel_graph);

 public:
  bool Run(const KernelGraphPtr &kernel_graph);

 private:
  size_t memory_budget_ = 0;
  size_t num_forward_;
  size_t first_grad_ = 0;
  std::vector<ARNodePtr> cnode_list_;
  std::vector<ARTensorPtr> tensor_list_;
};
}  // namespace auto_recompute
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_COMMON_RECOMPUTE_H_
