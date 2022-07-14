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

#include "plugin/device/ascend/optimizer/mindir/reduce_unify_mindir.h"

#include <vector>
#include <memory>
#include <string>
#include <algorithm>

#include "include/common/utils/utils.h"
#include "utils/ms_context.h"
#include "utils/trace_base.h"
#include "backend/common/optimizer/helper.h"
#include "runtime/device/kernel_info.h"
#include "backend/common/session/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"
#include "plugin/device/ascend/optimizer/optimizer_factory.h"

namespace mindspore {
namespace opt {
namespace {
constexpr size_t kReduceInputTensorNum = 1;
}

const BaseRef ReduceUnifyMindIR::DefinePattern() const {
  VarPtr Xs = std::make_shared<SeqVar>();
  // Match Reduce pattern op like (ReduceMean ... ReduceMax ReduceSum) whose axis attr need to convert to input
  VectorRef reduce_sum({std::make_shared<Primitive>("ReduceSum"), Xs});
  return reduce_sum;
}

const AnfNodePtr ReduceUnifyMindIR::Process(const FuncGraphPtr &graph, const AnfNodePtr &node,
                                               const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);
  auto reduce_op = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(reduce_op);

  /*
  if (reduce_op is not op whose axis attr need to convert to input) {
    return nullptr;
  }
  */

  auto input_num = common::AnfAlgo::GetInputTensorNum(reduce_op);
  if (input_num != kReduceInputTensorNum) {
    MS_LOG(EXCEPTION) << "The input tensor num [" << input_num
                      << "] of node " + reduce_op->DebugString() + " is not " << kReduceInputTensorNum
                      << trace::DumpSourceLines(node);
  }

  // convert attr to input
  kernel::SetReduceAxisToInput(reduce_op, graph);

  return reduce_op;
}
// this pass need to be add after ascend backend optimization process
MS_PASS_FACTORY_REG(PatternProcessPass, reduce_unify_mindir, ReduceUnifyMindIR, kMindIRPass);
}  // namespace opt
}  // namespace mindspore