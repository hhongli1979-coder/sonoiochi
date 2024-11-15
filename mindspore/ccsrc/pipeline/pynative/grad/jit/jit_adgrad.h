/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PIPELINE_PYNATIVE_GRAD_JIT_JIT_ADGRAD_H_
#define MINDSPORE_MINDSPORE_CCSRC_PIPELINE_PYNATIVE_GRAD_JIT_JIT_ADGRAD_H_

#include <vector>
#include <memory>
#include <string>
#include "ir/anf.h"
#include "ir/tensor.h"
#include "pipeline/pynative/base.h"
#include "pipeline/pynative/grad/top_cell.h"
#include "pipeline/pynative/grad/auto_grad.h"
#include "pipeline/jit/ps/resource.h"

namespace mindspore {
namespace pynative {

class JitAdGrad {
 public:
  JitAdGrad(const FuncGraphPtr &fprop_graph, const abstract::AbstractBasePtrList &input_abs,
            const std::vector<ValuePtr> &input_value, const abstract::AbstractBasePtr &out_abs, bool need_reuse)
      : fprop_graph_(fprop_graph),
        input_abs_(input_abs),
        input_value_(input_value),
        out_abs_(out_abs),
        need_reuse_forward_node_(need_reuse) {
    Init();
  }
  ~JitAdGrad() = default;

  void Init();
  FuncGraphPtr GenerateBpropGraph();
  FuncGraphPtr GenerateForwardGraph(const FuncGraphPtr &jit_forward_graph);
  void set_forward_output_abs(const abstract::AbstractBasePtr &forward_abs, bool do_dout_plant);

 private:
  FuncGraphPtr fprop_graph_;
  FuncGraphPtr forward_graph_;
  FuncGraphPtr basic_graph_;
  abstract::AbstractBasePtrList input_abs_{};
  std::vector<ValuePtr> input_value_{};
  abstract::AbstractBasePtr out_abs_{nullptr};
  bool need_reuse_forward_node_{false};
  std::vector<FuncGraphPtr> fprop_sub_fgs_{};
  AnfNodePtrList replace_nodes_{};
  abstract::AbstractBasePtrList replace_nodes_abs_{};
};
using JitAdGradPtr = std::shared_ptr<JitAdGrad>;
}  // namespace pynative
}  // namespace mindspore

#endif  // MINDSPORE_MINDSPORE_CCSRC_PIPELINE_PYNATIVE_GRAD_JIT_JIT_ADGRAD_H_
