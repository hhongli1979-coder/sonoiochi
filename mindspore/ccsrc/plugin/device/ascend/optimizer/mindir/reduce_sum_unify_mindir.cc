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

#include "plugin/device/ascend/optimizer/mindir/reduce_sum_unify_mindir.h"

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
#include "kernel/common_utils.h"

namespace mindspore {
namespace opt {
namespace {
constexpr size_t kReduceSumInputTensorNum = 2;
constexpr size_t kReduceSumAxisInputIndex = 2;
constexpr size_t kReduceSumInputSizeWithoutAxis = 1;

std::vector<int64_t> GetAxisList(CNodePtr reduce_sum) {
  auto axis_node = reduce_sum->input(kReduceSumAxisInputIndex);
  MS_EXCEPTION_IF_NULL(axis_node);
  ValuePtr axis_value;
  if (axis_node->isa<Parameter>()) {
    axis_value = axis_node->cast<ParameterPtr>()->default_param();
    if (axis_value == nullptr) {
      return {};
    }
    MS_LOG(ERROR) << "this parameter node's default param: " << axis_node->cast<ParameterPtr>()->has_default();
  } else if (axis_node->isa<ValueNode>()) {
    axis_value = axis_node->cast<ValueNodePtr>()->value();
    MS_EXCEPTION_IF_NULL(axis_value);
  } else {
    MS_LOG(EXCEPTION) << "The reduce node [" << reduce_sum->DebugString() << "] is not ValueNode or Parameter";
  }

  if (axis_value->isa<tensor::Tensor>()) {
    return kernel::GetReduceAxisFromInput(reduce_sum);
  }

  std::vector<int64_t> axis_list;
  if (axis_value->isa<Int64Imm>()) {
    (void)axis_list.emplace_back(GetValue<int64_t>(axis_value));
  } else {
    axis_list = GetValue<std::vector<int64_t>>(axis_value);
  }
  return axis_list;
}
}  // namespace

const BaseRef ReduceSumUnifyMindIR::DefinePattern() const {
  VarPtr Xs = std::make_shared<SeqVar>();
  VectorRef reduce_sum({std::make_shared<Primitive>("ReduceSum"), Xs});
  return reduce_sum;
}

const AnfNodePtr ReduceSumUnifyMindIR::Process(const FuncGraphPtr &graph, const AnfNodePtr &node,
                                               const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);
  auto reduce_sum = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(reduce_sum);
  auto input_num = common::AnfAlgo::GetInputTensorNum(reduce_sum);
  if (input_num != kReduceSumInputTensorNum) {
    MS_LOG(EXCEPTION) << "The input tensor size[" << input_num << "] of node " + reduce_sum->DebugString() + " is not "
                      << kReduceSumInputTensorNum << " input." << trace::DumpSourceLines(node);
  }
  auto axis_list = GetAxisList(reduce_sum);
  auto input_x_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(reduce_sum, kIndex0);
  if (!axis_list.empty()) {
    return reduce_sum;
  }
  // reduce sum operator had a empty tuple axes input before, and need to add a equivalent axes_tuple input here.
  std::vector<int64_t> axes;
  for (size_t i = 0; i <= input_x_shape.size(); i++) {
    axes.emplace_back(i);
  }

  auto axis_tensor = std::make_shared<tensor::Tensor>(axes);

  auto axis_node = reduce_sum->input(kReduceSumAxisInputIndex);
  if (axis_node->isa<ValueNode>()) {
    axis_node->cast<ValueNodePtr>()->set_value(axis_tensor);
    axis_node->cast<ValueNodePtr>()->set_abstract(axis_tensor->ToAbstract());
  } else {
    axis_node->cast<ParameterPtr>()->set_default_param(axis_tensor);
  }
  return reduce_sum;
}
}  // namespace opt
}  // namespace mindspore
