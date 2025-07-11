/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_JIT_GRAD_BPROP_GENERATOR_H
#define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_JIT_GRAD_BPROP_GENERATOR_H

#include <vector>
#include <memory>
#include <string>
#include <utility>
#include "ir/anf.h"
#include "ir/tensor.h"
#include "mindspore/core/include/ir/manager.h"

namespace mindspore {
namespace opt {
constexpr auto kTopCellWithRecompute = "top_cell_with_recompute";
constexpr auto kOutputNoRecompute = "output_no_recompute";
constexpr auto kHasDictOutput = "has_dict_output";

class BpropGenerator {
 public:
  BpropGenerator(const FuncGraphPtr &fprop_graph, const FuncGraphPtr &primal_graph, bool need_reuse_forward_node)
      : fprop_graph_(fprop_graph), primal_graph_(primal_graph), need_reuse_forward_node_(need_reuse_forward_node) {
    Init();
  }
  ~BpropGenerator() = default;

  void Init();
  FuncGraphPtr GenerateBpropGraph();
  FuncGraphPtr GenerateForwardGraph();
  void EraseUnusedReuseCNode(const FuncGraphPtr &bprop_fg);
  FuncGraphPtr GetBpropGraphBeforeOpt();

 private:
  void ReusePrimalCNode(const FuncGraphPtr &k_fg, const FuncGraphPtr &top_fg, bool top_cell_do_recompute);
  void ReuseCustomBpropForwardOutput(const FuncGraphPtr &k_fg, const FuncGraphPtr &top_fg);

  // Original fprop graph, used to get bprop graph
  FuncGraphPtr fprop_graph_{nullptr};
  // Original primal graph, append reused nodes to get actual forward graph
  FuncGraphPtr primal_graph_{nullptr};
  // Generated bprop graph
  FuncGraphPtr bprop_graph_{nullptr};
  // Modified forward graph
  FuncGraphPtr forward_graph_{nullptr};
  // Graph for invalid view dout check
  FuncGraphPtr bprop_graph_before_opt_{nullptr};
  bool need_reuse_forward_node_;
  std::vector<FuncGraphPtr> fprop_sub_fgs_{};
  AnfNodePtrList replace_nodes_{};
  abstract::AbstractBasePtrList replace_nodes_abs_{};
  size_t bprop_origin_param_size_;
};
using BpropGeneratorPtr = std::shared_ptr<BpropGenerator>;
}  // namespace opt
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_JIT_GRAD_BPROP_GENERATOR_H
