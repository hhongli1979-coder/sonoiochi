/**
 * This is the C++ adaptation and derivative work of Myia (https://github.com/mila-iqia/myia/).
 *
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

#include "frontend/operator/composite/starred_operation.h"
#include <algorithm>
#include <vector>

#include "mindspore/core/ops/sequence_ops.h"
#include "mindspore/core/ops/array_ops.h"

namespace mindspore {
// namespace to support composite operators definition
namespace prim {
using mindspore::abstract::AbstractBase;
using mindspore::abstract::AbstractScalar;
using mindspore::abstract::AbstractSequence;
using mindspore::abstract::AbstractSequencePtr;
using mindspore::abstract::AbstractTensor;
using mindspore::abstract::AbstractTuple;

// x = (1, 2, 3, 4)
// a, *b, c = x    // targets(a, *b, c) = assign(x)
// a = 1, *b = [2, 3], c = 4
// convert:
// StarredGetItem(sequence, position_in_target, targets_num)
// *b: StarredGetItem(x, 1, 3)
// output: *b = makelist(getitem(x, 1), getitem(x, 2))
FuncGraphPtr StarredGetItem::GenerateFuncGraph(const AbstractBasePtrList &args_abs_list) {
  // Check inputs
  constexpr size_t starred_getitem_args_size = 3;
  constexpr size_t sequence_index = 0;
  constexpr size_t position_in_target_index = 1;
  constexpr size_t targets_num_index = 2;

  if (args_abs_list.size() != starred_getitem_args_size) {
    MS_LOG(EXCEPTION) << "For 'StarredGetItem', the number of input should be " << starred_getitem_args_size
                      << ", but got " << args_abs_list.size();
  }

  auto first_input__abs = args_abs_list[sequence_index];
  MS_EXCEPTION_IF_NULL(first_input__abs);
  if (!first_input__abs->isa<AbstractSequence>()) {
    MS_LOG(EXCEPTION) << "The first input of StarredGetItem operation must be sequence, but got "
                      << first_input__abs->ToString();
  }
  auto seq_abs = first_input__abs->cast<AbstractSequencePtr>();
  auto elements = seq_abs->elements();
  size_t elements_size = elements.size();

  auto pos_abs = args_abs_list[position_in_target_index];
  MS_EXCEPTION_IF_NULL(pos_abs);
  int64_t position_in_target = GetValue<int64_t>(pos_abs->GetValueTrack());

  auto targets_num_abs = args_abs_list[targets_num_index];
  MS_EXCEPTION_IF_NULL(targets_num_abs);
  int64_t targets_num = GetValue<int64_t>(targets_num_abs->GetValueTrack());

  FuncGraphPtr ret_graph = std::make_shared<FuncGraph>();
  ret_graph->set_flag(FUNC_GRAPH_FLAG_CORE, true);

  std::vector<AnfNodePtr> make_list_inputs;
  make_list_inputs.push_back(NewValueNode(prim::kPrimMakeList));
  int64_t list_input_num = elements_size - (targets_num - 1);
  auto assign_node = ret_graph->add_parameter();

  for (int64_t index = 0; index < list_input_num; ++index) {
    auto get_item_prim = NewValueNode(prim::kPrimTupleGetItem);
    std::vector<AnfNodePtr> get_item_inputs{get_item_prim, assign_node};
    auto index_value = NewValueNode(static_cast<int64_t>(position_in_target + index));
    get_item_inputs.push_back(index_value);
    auto get_item = ret_graph->NewCNodeInOrder(get_item_inputs);
    make_list_inputs.push_back(get_item);
  }

  for (size_t idx = 0; idx < args_abs_list.size() - 1; idx++) {
    (void)ret_graph->add_parameter();
  }

  auto list_out = ret_graph->NewCNodeInOrder(make_list_inputs);
  ret_graph->set_output(list_out);
  return ret_graph;
}

// x = [1, 2, 3, 4]
// a = *x    // targets(a) = assign(*x)
// a = (1, 2, 3, 4)
// convert:
// StarredUnpack(sequence)
// a: StarredUnpack(x)
FuncGraphPtr StarredUnpack::GenerateFuncGraph(const AbstractBasePtrList &args_abs_list) {
  // Check inputs
  constexpr size_t starred_unpack_args_size = 1;
  constexpr size_t sequence_index = 0;
  if (args_abs_list.size() != starred_unpack_args_size) {
    MS_LOG(EXCEPTION) << "For 'StarredUnpack', the number of input should be " << starred_unpack_args_size
                      << ", but got " << args_abs_list.size();
  }
  auto &unpack_arg = args_abs_list[sequence_index];
  MS_EXCEPTION_IF_NULL(unpack_arg);
  FuncGraphPtr ret_graph = std::make_shared<FuncGraph>();
  ret_graph->set_flag(FUNC_GRAPH_FLAG_CORE, true);
  if (unpack_arg->isa<AbstractScalar>()) {
    auto arg_scalar = dyn_cast_ptr<AbstractScalar>(unpack_arg);
    const auto &arg_value = arg_scalar->GetValueTrack();
    if (arg_value->isa<StringImm>()) {
      auto str = arg_value->cast_ptr<StringImm>();
      MS_EXCEPTION_IF_NULL(str);
      std::string str_value = str->value();
      AbstractBasePtrList ptr_list;
      for (size_t index = 0; index < str_value.size(); ++index) {
        std::stringstream stream;
        stream << str_value[index];
        string index_str = stream.str();
        auto index_abs = std::make_shared<AbstractScalar>(static_cast<std::string>(index_str));
        ptr_list.push_back(index_abs);
      }
      auto tuple_abs = std::make_shared<abstract::AbstractTuple>(ptr_list);
      auto unpack_node = ret_graph->add_parameter();
      unpack_node->set_abstract(tuple_abs);
      ret_graph->set_output(unpack_node);
      return ret_graph;
    }
  } else if (unpack_arg->isa<AbstractSequence>()) {
    auto abs_seq = args_abs_list[0]->cast<AbstractSequencePtr>();
    const auto &elements = abs_seq->elements();
    auto tuple_abs = std::make_shared<abstract::AbstractTuple>(elements);
    auto unpack_node = ret_graph->add_parameter();
    unpack_node->set_abstract(tuple_abs);
    ret_graph->set_output(unpack_node);
    return ret_graph;
  } else if (unpack_arg->isa<AbstractTensor>()) {
    auto input = ret_graph->add_parameter();
    auto prim = prim::kPrimUnstack;
    auto unstack_node = ret_graph->NewCNodeInOrder({NewValueNode(prim), input});
    prim->set_attr(kAttrAxis, MakeValue(static_cast<int64_t>(0)));
    ret_graph->set_output(unstack_node);
    return ret_graph;
  }
  MS_LOG(INTERNAL_EXCEPTION) << "The object is not iterable, " << unpack_arg->ToString();
}
}  // namespace prim
}  // namespace mindspore
