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

#include "frontend/operator/composite/reduce.h"

#include <algorithm>
#include <memory>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>

#include "abstract/abstract_function.h"
#include "abstract/abstract_value.h"
#include "abstract/dshape.h"
#include "frontend/operator/ops.h"
#include "include/common/fallback.h"
#include "include/common/pybind_api/api_register.h"
#include "ir/anf.h"
#include "ir/func_graph.h"
#include "mindspore/core/ops/sequence_ops.h"
#include "mindspore/core/utils/ms_context.h"
#include "pipeline/jit/ps/debug/trace.h"
#include "pipeline/jit/ps/fallback.h"

namespace mindspore {
// namespace to support composite operators definition
namespace prim {
using FuncGraphAbstractClosure = mindspore::abstract::FuncGraphAbstractClosure;

enum InputArgsSize : size_t { kSequenceNoInit = 1, kSequenceAndInit = 2, kDictionaryAndInit = 2 };

enum IndexOfSequence : size_t { kSequenceFirstElemIndex = 0, kSequenceSecondElemIndex = 1 };

enum SequenceSize : size_t { kNoneElem = 0, kOneElem = 1, kTwoElems = 2 };

enum AgrsSize : size_t { kOneArg = 1, kTwoArgs = 2, kThreeArgs = 3 };

// Get the prim::kPrimListGetItem or prim::kPrimTupleGetItem based on the input
// type.
inline PrimitivePtr Reduce::GetPrimSequenceGetItem(const TypePtr &type) {
  if (type->type_id() == kObjectTypeList) {
    MS_LOG(DEBUG) << "GetPrimListGetItem called";
    return prim::kPrimListGetItem;
  }
  if (type->type_id() == kObjectTypeTuple || type->type_id() == kObjectTypeDictionary) {
    MS_LOG(DEBUG) << "GetPrimSquenceGetItem called";
    return prim::kPrimTupleGetItem;
  }
  MS_LOG(EXCEPTION) << "For reduce, expect a tuple, list or dictionary, but got " << type->ToString();
}

// Verify arguments and get the sequence size or dictionary size.
inline size_t Reduce::VerifyArgsAndGetElementsSize(const TypePtr &type) {
  size_t size = 0;
  // Get the sequence size.
  if (type->type_id() == kObjectTypeTuple) {
    auto tuple = std::dynamic_pointer_cast<Tuple>(type);
    if (tuple->dynamic_len()) {
      MS_LOG(EXCEPTION) << "For 'reduce()', the dynamic length input is"
                           "unsupported in graph mode";
    }
    size = tuple->elements().size();
  } else if (type->type_id() == kObjectTypeList) {
    auto list = std::dynamic_pointer_cast<List>(type);
    if (list->dynamic_len()) {
      MS_LOG(EXCEPTION) << "For 'reduce()', the dynamic length input is"
                           "unsupported in graph mode";
    }
    size = list->elements().size();
  } else if (type->type_id() == kObjectTypeDictionary) {
    auto dict = std::dynamic_pointer_cast<Dictionary>(type);
    size = dict->key_values().size();
  } else {
    MS_LOG(EXCEPTION) << "For reduce, expect a tuple, list or dictionary, but got " << type->ToString();
  }
  return size;
}

// When use reduce() in dictionary,such as use reduce() in the tuple of
// dictionary's keys. DictionaryReduce() make the dictionary's keys to be the
// tuple,and call the SequenceReduce() function.
AnfNodePtr Reduce::DictionaryReduce(const TypePtr &type, const FuncGraphPtr &func_graph, const AnfNodePtr &fn_arg,
                                    const AnfNodePtrList &args) {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(type);
  // Get the dict parameter's keys,making the keys to be the tuple.
  // Now,call_node is a tuple of keys.
  CNodePtr call_node = func_graph->NewCNodeInOrder({NewValueNode(prim::kPrimDictGetKeys), args[0]});
  size_t args_size = args.size();
  AnfNodePtrList new_args;
  new_args.push_back(call_node);

  // Add a initial value to the tuple of keys,and call the SequenceReduce()
  // function. The args[1] is a initial value.
  if (args_size == kDictionaryAndInit) {
    new_args.push_back(args[1]);
    return SequenceReduce(type, func_graph, fn_arg, new_args);
  }

  // If the args have no initial value, call the SequenceReduceNoInit() function.
  return SequenceReduceNoInit(type, func_graph, fn_arg, new_args);
}

// Tuples and Lists without initial value.
// Sequence is List or Tuple.
AnfNodePtr Reduce::SequenceReduceNoInit(const TypePtr &type, const FuncGraphPtr &func_graph, const AnfNodePtr &fn_arg,
                                        const AnfNodePtrList &args) {
  MS_EXCEPTION_IF_NULL(type);
  MS_EXCEPTION_IF_NULL(func_graph);
  size_t sequence_size = VerifyArgsAndGetElementsSize(type);
  // Legitimacy verification of input arguments.
  if (sequence_size == kNoneElem) {
    MS_EXCEPTION(TypeError) << "reduce() of empty sequence with no initial value";
  }
  CNodePtr call_node = nullptr;
  // Get the prim::kPrimListGetItem or prim::kPrimTupleGetItem based on the
  // input type.
  auto prim_sequence_get_item = GetPrimSequenceGetItem(type);
  // Tuple has only one element, return the element, such as reduce(lambda
  // x,y:x+y,(1,)) = 1.
  if (sequence_size == kOneElem) {
    call_node =
      func_graph->NewCNodeInOrder({NewValueNode(prim_sequence_get_item), args[0], NewValueNode(SizeToLong(0))});
    // Tuple has two or more elements.
  } else if (sequence_size >= kTwoElems) {
    call_node =
      func_graph->NewCNodeInOrder({NewValueNode(prim_sequence_get_item), args[0], NewValueNode(SizeToLong(0))});
    for (size_t i = 1; i < sequence_size; i++) {
      std::vector<AnfNodePtr> inputs;
      inputs.push_back(fn_arg);
      inputs.push_back(call_node);
      inputs.push_back(
        func_graph->NewCNodeInOrder({NewValueNode(prim_sequence_get_item), args[0], NewValueNode(SizeToLong(i))}));
      call_node = func_graph->NewCNodeInOrder(inputs);
    }
  }
  return call_node;
}

// Tuples and Lists with initial value.
// Sequence is List or Tuple.
AnfNodePtr Reduce::SequenceReduce(const TypePtr &type, const FuncGraphPtr &func_graph, const AnfNodePtr &fn_arg,
                                  const AnfNodePtrList &args) {
  MS_EXCEPTION_IF_NULL(type);
  MS_EXCEPTION_IF_NULL(func_graph);
  // Legitimacy verification of input arguments.
  size_t sequence_size = VerifyArgsAndGetElementsSize(type);
  CNodePtr call_node = nullptr;
  // If sequence has no element, return the initial value.
  // Such as reduce(lambdax,y:x+y,[],10) = 10.
  if (sequence_size == kNoneElem) {
    return args[1];
  }
  // Get the prim::kPrimListGetItem or prim::kPrimTupleGetItem based on the
  // input type.
  auto prim_sequence_get_item = GetPrimSequenceGetItem(type);
  for (size_t i = 0; i < sequence_size; i++) {
    std::vector<AnfNodePtr> inputs;
    inputs.push_back(fn_arg);
    // When dealing with the first sequence element, need to take out the first
    // sequence element and do a binary operation with the initial value.
    if (i == kSequenceFirstElemIndex) {
      inputs.push_back(args[1]);
      inputs.push_back(
        func_graph->NewCNodeInOrder({NewValueNode(prim_sequence_get_item), args[0], NewValueNode(SizeToLong(i))}));
      call_node = func_graph->NewCNodeInOrder(inputs);
    } else if (i >= kSequenceSecondElemIndex) {
      inputs.push_back(call_node);
      inputs.push_back(
        func_graph->NewCNodeInOrder({NewValueNode(prim_sequence_get_item), args[0], NewValueNode(SizeToLong(i))}));
      call_node = func_graph->NewCNodeInOrder(inputs);
    }
  }
  return call_node;
}

// Based on the input type,call the corresponding SequenceReduce() or
// DictionaryReduce() function.
AnfNodePtr Reduce::Make(const FuncGraphPtr &func_graph, const AnfNodePtr &fn_arg, const AnfNodePtrList &args,
                        const TypePtr &types_first) {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(types_first);
  // Get the input argments's size.
  size_t args_size = args.size();
  auto args_first = args[0];
  auto id = types_first->type_id();
  // Determine if the incoming parameter has an initial value.
  if (args_size == kSequenceNoInit) {
    switch (id) {
      case kObjectTypeList: {
        return SequenceReduceNoInit(types_first, func_graph, fn_arg, args);
      }
      case kObjectTypeTuple: {
        return SequenceReduceNoInit(types_first, func_graph, fn_arg, args);
      }
      case kObjectTypeDictionary: {
        return DictionaryReduce(types_first, func_graph, fn_arg, args);
      }
      default:
        MS_EXCEPTION(TypeError) << "reduce() arg 2 must support iteration";
    }
  } else if (args_size == kSequenceAndInit) {
    switch (id) {
      case kObjectTypeList: {
        return SequenceReduce(types_first, func_graph, fn_arg, args);
      }
      case kObjectTypeTuple: {
        return SequenceReduce(types_first, func_graph, fn_arg, args);
      }
      case kObjectTypeDictionary: {
        return DictionaryReduce(types_first, func_graph, fn_arg, args);
      }
      default:
        MS_EXCEPTION(TypeError) << "reduce() arg 2 must support iteration";
    }
  } else {
    return nullptr;
  }
}

FuncGraphPtr Reduce::GenerateFromTypes(const TypePtrList &args_abs_list) {
  FuncGraphPtr res_fg = std::make_shared<FuncGraph>();
  res_fg->set_flag(FUNC_GRAPH_FLAG_CORE, true);
  res_fg->set_flag(FUNC_GRAPH_FLAG_SPECIALIZE_PARAMETER, true);
  res_fg->debug_info()->set_name("reduce");

  AnfNodePtrList args;
  AnfNodePtr fn_param = nullptr;
  fn_param = res_fg->add_parameter();
  std::size_t args_size = args_abs_list.size();
  // The number of input parameters can only be 3 or 2
  // 3: The 1st parameter is the  binary operation, the 2nd parameter is
  // the sequence or the dictionary, and the 3rd parameter is the initial value.
  // 2: The 1st parameter is the binary operation, and the 2nd
  // parameter is the sequence or the dictionary.
  if (args_size < kTwoArgs) {
    MS_EXCEPTION(TypeError) << "reduce expects at least 2 arguments, but got " << args_size;
  }
  if (args_size > kThreeArgs) {
    MS_EXCEPTION(TypeError) << "reduce expects at most 3 arguments, but got " << args_size;
  }
  for (std::size_t i = 1; i < args_size; ++i) {
    MS_LOG(DEBUG) << "GenerateFromTypes for elements from " << args_abs_list[i]->ToString() << ".";
    args.push_back(res_fg->add_parameter());
  }
  res_fg->set_output(Make(res_fg, fn_param, args, args_abs_list[1]));
  return res_fg;
}
}  // namespace prim
}  // namespace mindspore
