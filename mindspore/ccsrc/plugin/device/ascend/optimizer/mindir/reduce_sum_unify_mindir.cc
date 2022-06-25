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

std::vector<int64_t> GetAxisList(AnfNodePtr axis_node) {
  auto value_node = axis_node->cast<ValueNodePtr>();
  MS_EXCEPTION_IF_NULL(value_node);
  auto axis_value = value_node->value();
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
  auto ms_context = MsContext::GetInstance();
  std::vector<int64_t> axis_list;
  auto reduce_sum = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(reduce_sum);
  auto input_num = common::AnfAlgo::GetInputTensorNum(reduce_sum);
  if (input_num == kReduceSumInputSizeWithoutAxis) {
    // const axis input has been converted to attr
    axis_list = kernel::GetReduceAttrAxis(reduce_sum);
  } else if (input_num == kReduceSumInputTensorNum) {
    axis_list = GetAxisList(reduce_sum->input(kReduceSumAxisInputIndex));
  } else {
    MS_LOG(EXCEPTION) << "The input tensor size[" << input_num
                      << "] of node " + reduce_sum->DebugString() + " is greater than " << kReduceSumInputTensorNum
                      << trace::DumpSourceLines(node);
  }
  auto input_x_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(reduce_sum, kIndex0);
  if (!axis_list.empty()) {
    return reduce_sum;
  }
  // reduce sum operator had a empty tuple axes input before, and need to add a equivalent axes_tuple input here.
  ValuePtrList list;
  for (size_t i = 0; i <= input_x_shape.size(); i++) {
    list.emplace_back(std::make_shared<Int64Imm>(i));
  }
  auto axis_tuple = MakeValue(std::make_shared<ValueTuple>(list));
  auto value_node = NewValueNode(axis_tuple);
  MS_EXCEPTION_IF_NULL(value_node);
  value_node->set_scope(reduce_sum->scope());
  value_node->set_abstract(axis_tuple->ToAbstract());
  if (input_num == kReduceSumInputSizeWithoutAxis) {
    reduce_sum->add_input(value_node);
  } else {
    reduce_sum->set_input(kReduceSumAxisInputIndex, value_node);
  }

  return reduce_sum;
}
}  // namespace opt
}  // namespace mindspore
