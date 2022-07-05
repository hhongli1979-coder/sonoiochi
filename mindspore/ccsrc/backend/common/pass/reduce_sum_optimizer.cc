/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "backend/common/pass/reduce_sum_optimizer.h"
#include <vector>
#include "include/common/utils/anfalgo.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace opt {
namespace {
const int axis_input_index = 2;

bool IsNeedComputeRank(const CNodePtr &cnode) {
  MS_EXCEPTION_IF_NULL(cnode);
  auto axis_input = cnode->input(axis_input_index);
  MS_EXCEPTION_IF_NULL(axis_input);
  if (!IsValueNode<ValueTuple>(axis_input)) {
    return false;
  }
  auto value_node = axis_input->cast<ValueNodePtr>();
  MS_EXCEPTION_IF_NULL(value_node);
  auto value = value_node->value();
  MS_EXCEPTION_IF_NULL(value);
  if (value->isa<ValueTuple>()) {
    auto value_tuple = value->cast<ValueTuplePtr>();
    MS_EXCEPTION_IF_NULL(value_tuple);
    if (value_tuple->value().empty()) {
      return true;
    }
    for (auto &iter : value_tuple->value()) {
      auto item = GetValue<int64_t>(iter->cast<ScalarPtr>());
      if (item < 0) {
        return true;
      }
    }
  }
  return false;
}
}  // namespace

AnfNodePtr ReduceSumOptimizer::InsertAssistNode(const CNodePtr &cnode, const KernelGraphPtr &) const {
  // the input dim is unknown, need rank + range, don't supported now;
  MS_LOG(EXCEPTION)
    << "Can not support the case that input is dim unknown and axis is empty or axis contain value less 0. node: "
    << trace::DumpSourceLines(cnode);
}

// create a new assist value node to deal with the following two case
// 1: the axis_input is empty, the new tensor of the new value node should be 'range(shape.size())',
// the shape is the first input'shape of ReduceSum;
// 2: the value of axis_input contain the value less 0,
// the new tensor of the new value node should be "shape.size() + the_old_value_less_0",
// the shape is the first input'shape of ReduceSum;
AnfNodePtr ReduceSumOptimizer::NewAssistValueNode(const CNodePtr &cnode, const KernelGraphPtr &kernel_graph) const {
  // axis is a tuple ,maybe empty or contain a value less 0;
  auto axis_input = cnode->input(axis_input_index);
  if (!IsValueNode<ValueTuple>(axis_input)) {
    return nullptr;
  }
  auto value_node = axis_input->cast<ValueNodePtr>();
  MS_EXCEPTION_IF_NULL(value_node);
  auto value_tuple = GetValue<ValueTuplePtr>(value_node->value());
  std::vector<int64_t> axes_value;
  auto x_shape = dyn_cast<abstract::Shape>(cnode->input(1)->Shape());
  if (!value_tuple->value().empty()) {
    // case 1: tensor is empty;
    for (size_t i = 0; i < x_shape->shape().size(); i++) {
      axes_value.emplace_back(SizeToLong(i));
    }
  } else {
    // case 2: contain value less 0;
    for (auto &iter : value_tuple->value()) {
      auto item = GetValue<int64_t>(iter->cast<ScalarPtr>());
      if (item < 0) {
        (void)axes_value.emplace_back(item + static_cast<int64_t>(x_shape->shape().size()));
      } else {
        (void)axes_value.emplace_back(item);
      }
    }
  }
  auto primitive = common::AnfAlgo::GetCNodePrimitive(cnode);
  primitive->AddAttr(kAttrAxis, MakeValue<std::vector<int64_t>>(axes_value));
  std::vector<AnfNodePtr> new_inputs{common::AnfAlgo::GetCNodePrimitiveNode(cnode)};
  new_inputs.push_back(cnode->input(1));

  auto valuePtr = MakeValue<std::vector<int64_t>>(axes_value);
  auto assist_node = NewValueNode(valuePtr);
  assist_node->set_abstract(std::make_shared<abstract::AbstractTensor>(kInt64, axes_value));
  auto assist_value_node = kernel_graph->NewValueNode(assist_node);
  new_inputs.push_back(assist_value_node);

  auto new_node = NewCNode(cnode, kernel_graph);
  MS_EXCEPTION_IF_NULL(new_node);
  new_node->set_inputs(new_inputs);
  return new_node;
}

const AnfNodePtr ReduceSumOptimizer::Process(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                             const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(node);
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device = ms_context->get_param<std::string>(MS_CTX_DEVICE_TARGET);
  if (!common::AnfAlgo::IsDynamicShape(cnode) && device != kAscendDevice) {
    MS_LOG(DEBUG) << "Current node is not dynamic shape or current device is not ascend, skip!";
    return nullptr;
  }
  auto kernel_graph = func_graph->cast<std::shared_ptr<session::KernelGraph>>();
  MS_EXCEPTION_IF_NULL(kernel_graph);
  if (AnfUtils::IsDimUnknown(cnode) && IsNeedComputeRank(cnode)) {
    return InsertAssistNode(cnode, kernel_graph);
  }
  return NewAssistValueNode(cnode, kernel_graph);
}

const BaseRef ReduceSumOptimizer::DefinePattern() const {
  std::shared_ptr<Var> Xs = std::make_shared<SeqVar>();
  return VectorRef({prim::kPrimReduceSum, Xs});
}
}  // namespace opt
}  // namespace mindspore
