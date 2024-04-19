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
#include <utility>
#include <vector>

#include "mindspore/core/ops/sequence_ops.h"
#include "ir/anf.h"
#include "ir/func_graph.h"
#include "abstract/abstract_value.h"
#include "abstract/abstract_function.h"
#include "abstract/dshape.h"
#include "include/common/fallback.h"
#include "include/common/pybind_api/api_register.h"
#include "pipeline/jit/ps/debug/trace.h"
#include "frontend/operator/ops.h"
#include "mindspore/core/utils/ms_context.h"
#include "pipeline/jit/ps/fallback.h"

namespace mindspore {
// namespace to support composite operators definition
namespace prim {
using FuncGraphAbstractClosure = mindspore::abstract::FuncGraphAbstractClosure;

enum InputArgsSize : size_t{kSequenceNoInit = 1,kSequenceAndInit = 2};

enum IndexOfSquence : size_t{kSquenceFirstElemIndex = 0,kSquenceSecondElemIndex = 1};

enum SquenceSize : size_t{kNoneElem = 0,kOneElem = 1,kTwoElems = 2};

// Only lists without initial value.
AnfNodePtr Reduce::ListReduceNoInit(const std::shared_ptr<List> &type, const FuncGraphPtr &func_graph,
                                    const AnfNodePtr &fn_arg, const ArgsPairList &arg_pairs){
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(type);
  size_t size = type->elements().size();
  //Legitimacy verification of input arguments.
  auto lhs = std::dynamic_pointer_cast<List>(arg_pairs[0].second);
  if (lhs == nullptr) {
    MS_LOG(EXCEPTION)<<"The first element in Reduce has wrong type, expected a List, but got "
                      <<arg_pairs[0].second->ToString()<<".";
  }
  if (lhs->dynamic_len()) {
    MS_LOG(EXCEPTION)<<"For 'reduce', the dynamic length input is unsupported in graph mode";
  }
  if(size == kNoneElem){
  MS_LOG(EXCEPTION)<<"For 'reduce', if there are no initial value, the size of list is 0, which is not allowed.";
  }
  CNodePtr call_node = nullptr;
  //List has only one element.
  if(size == kOneElem){
    call_node = func_graph->NewCNodeInOrder({NewValueNode(prim::kPrimListGetItem), 
                          arg_pairs[0].first, NewValueNode(SizeToLong(0))});
  }else if(size >= kTwoElems){
    call_node = func_graph->NewCNodeInOrder({NewValueNode(prim::kPrimListGetItem), 
                          arg_pairs[0].first, NewValueNode(SizeToLong(0))});
    for(size_t i = 1;i < size;i++){
      std::vector<AnfNodePtr> inputs;
      inputs.push_back(fn_arg);
      inputs.push_back(call_node);
      inputs.push_back(func_graph->NewCNodeInOrder({NewValueNode(prim::kPrimListGetItem), 
                          arg_pairs[0].first, NewValueNode(SizeToLong(i))}));
      call_node = func_graph->NewCNodeInOrder(inputs);
      inputs.clear();
    }
  }
  return call_node;
}

// Only tuples without initial value.
AnfNodePtr Reduce::TupleReduceNoInit(const std::shared_ptr<Tuple> &type, const FuncGraphPtr &func_graph,
                                    const AnfNodePtr &fn_arg, const ArgsPairList &arg_pairs){
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(type);
  size_t size = type->elements().size();
  //Legitimacy verification of input arguments.
  auto lhs = std::dynamic_pointer_cast<Tuple>(arg_pairs[0].second);
  if (lhs == nullptr) {
    MS_LOG(EXCEPTION)<<"The first element in Reduce has wrong type, expected a Tuple, but got "
                      <<arg_pairs[0].second->ToString()<<".";
  }
  if (lhs->dynamic_len()) {
    MS_LOG(EXCEPTION)<<"For 'reduce', the dynamic length input is unsupported in graph mode";
  }
  if(size == kNoneElem){
    MS_LOG(EXCEPTION)<<"For 'reduce', if there are no initial value, the size of tuple is 0, which is not allowed.";
  }
  CNodePtr call_node = nullptr;
  //Tuple has only one element.
  if(size == kOneElem){
    call_node = func_graph->NewCNodeInOrder({NewValueNode(prim::kPrimListGetItem), 
                          arg_pairs[0].first, NewValueNode(SizeToLong(0))});
  }else if(size >= kTwoElems){
    call_node = func_graph->NewCNodeInOrder({NewValueNode(prim::kPrimListGetItem), 
                          arg_pairs[0].first, NewValueNode(SizeToLong(0))});
    for(size_t i = 1;i < size;i++){
      std::vector<AnfNodePtr> inputs;
      inputs.push_back(fn_arg);
      inputs.push_back(call_node);
      inputs.push_back(func_graph->NewCNodeInOrder({NewValueNode(prim::kPrimListGetItem), 
                          arg_pairs[0].first, NewValueNode(SizeToLong(i))}));
      call_node = func_graph->NewCNodeInOrder(inputs);
      inputs.clear();
    }
  }
  return call_node;
}

// Lists and initial value.
AnfNodePtr Reduce::ListReduce(const std::shared_ptr<List> &type, const FuncGraphPtr &func_graph,
                              const AnfNodePtr &fn_arg, const ArgsPairList &arg_pairs) {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(type);
  size_t size = type->elements().size();
  //Legitimacy verification of input arguments.
  auto lhs = std::dynamic_pointer_cast<List>(arg_pairs[0].second);
  if(lhs == nullptr){
    MS_LOG(EXCEPTION)<<"The first element in Reduce has wrong type, expected a List, but got "
                  <<arg_pairs[0].second->ToString()<<".";
  }
  if(lhs->dynamic_len()){
    MS_LOG(EXCEPTION)<<"For 'reduce', the dynamic length input is unsupported in graph mode";
  }
  CNodePtr call_node = nullptr;
  //List has no elements.
  if(size == kNoneElem){
    return arg_pairs[1].first;
  }
  for(size_t i = 0;i < size;i++){
    std::vector<AnfNodePtr> inputs;
    inputs.push_back(fn_arg);
    if(i == kSquenceFirstElemIndex){
      inputs.push_back(arg_pairs[1].first);
      inputs.push_back(func_graph->NewCNodeInOrder({NewValueNode(prim::kPrimListGetItem), 
                          arg_pairs[0].first, NewValueNode(SizeToLong(i))}));;
      call_node = func_graph->NewCNodeInOrder(inputs);
    }else if(i >= kSquenceSecondElemIndex){
      inputs.push_back(call_node);
      inputs.push_back(func_graph->NewCNodeInOrder({NewValueNode(prim::kPrimListGetItem), 
                          arg_pairs[0].first, NewValueNode(SizeToLong(i))}));;
      call_node = func_graph->NewCNodeInOrder(inputs);
    }
  }
  return call_node;
}


// Tuples and initial value.
AnfNodePtr Reduce::TupleReduce(const std::shared_ptr<Tuple> &type, const FuncGraphPtr &func_graph,
                              const AnfNodePtr &fn_arg, const ArgsPairList &arg_pairs) {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(type);
  size_t size = type->elements().size();
  //Legitimacy verification of input arguments.
  auto lhs = std::dynamic_pointer_cast<Tuple>(arg_pairs[0].second);
  if(lhs == nullptr){
    MS_LOG(EXCEPTION)<<"The first element in Reduce has wrong type, expected a Tuple, but got "
                  <<arg_pairs[0].second->ToString()<<".";
  }
  if(lhs->dynamic_len()){
    MS_LOG(EXCEPTION)<<"For 'reduce', the dynamic length input is unsupported in graph mode";
  }
  CNodePtr call_node = nullptr;
  //List has no elements.
  if(size == kNoneElem){
    return arg_pairs[1].first;
  }
  for(size_t i = 0;i < size;i++){
    std::vector<AnfNodePtr> inputs;
    inputs.push_back(fn_arg);
    if(i == kSquenceFirstElemIndex){
      inputs.push_back(arg_pairs[1].first);
      inputs.push_back(func_graph->NewCNodeInOrder({NewValueNode(prim::kPrimListGetItem), 
                          arg_pairs[0].first, NewValueNode(SizeToLong(i))}));;
      call_node = func_graph->NewCNodeInOrder(inputs);
    }else if(i >= kSquenceSecondElemIndex){
      inputs.push_back(call_node);
      inputs.push_back(func_graph->NewCNodeInOrder({NewValueNode(prim::kPrimListGetItem), 
                          arg_pairs[0].first, NewValueNode(SizeToLong(i))}));;
      call_node = func_graph->NewCNodeInOrder(inputs);
    }
  }
  return call_node;
}


AnfNodePtr Reduce::Make(const FuncGraphPtr &func_graph, const AnfNodePtr &fn_arg, const ArgsPairList &arg_pairs) {
  if (arg_pairs.empty()) {
    MS_EXCEPTION(TypeError) << "The Reduce operator must have at least two arguments. But the size of arguments is "
                            << (arg_pairs.size() + 1) << ".";
  }
  int arg_size = arg_pairs.size();
  auto arg_pair_squence = arg_pairs[0];
  auto id = arg_pair_squence.second->type_id();
  //Determine if the incoming parameter has an initial value.
  if(arg_size == kSequenceNoInit){
    switch(id){
      case kObjectTypeList:{
        auto type_list = std::static_pointer_cast<List>(arg_pair_squence.second);//转成list类型
        return ListReduceNoInit(type_list, func_graph, fn_arg, arg_pairs);
      }
      case kObjectTypeTuple:{
        auto type_tuple = std::static_pointer_cast<Tuple>(arg_pair_squence.second);//转成tuple类型
        return TupleReduceNoInit(type_tuple, func_graph, fn_arg, arg_pairs);
      }
      default:
        MS_LOG(EXCEPTION) << "Reduce can only be applied to list, tuple, but got " << arg_pair_squence.second->ToString() << ".";
    }
  }else if(arg_size == kSequenceAndInit){
    switch(id){
      case kObjectTypeList:{
        auto type_list = std::static_pointer_cast<List>(arg_pair_squence.second);//转成list类型
        return ListReduce(type_list, func_graph, fn_arg, arg_pairs);
      }
      case kObjectTypeTuple:{
        auto type_tuple = std::static_pointer_cast<Tuple>(arg_pair_squence.second);//转成tuple类型
        return TupleReduce(type_tuple, func_graph, fn_arg, arg_pairs);
      }
      default:
        MS_LOG(EXCEPTION) << "Reduce can only be applied to list, tuple, but got " << arg_pair_squence.second->ToString() << ".";
    }
  }else{
    return nullptr;
  }
}

FuncGraphPtr Reduce::GenerateFromTypes(const TypePtrList &args_abs_list) {
  bool convert_to_interpret = std::any_of(args_abs_list.begin() + 1, args_abs_list.end(), [](const TypePtr &type) {
    MS_EXCEPTION_IF_NULL(type);
    return type->isa<AnyType>() || type->isa<External>();
  });
  if (convert_to_interpret) {
    FuncGraphPtr func_graph = std::make_shared<FuncGraph>();
    const std::vector<std::string> funcs_str{"reduce"};
    auto ret_node = fallback::GeneratePyInterpretWithAbstract(func_graph, funcs_str, args_abs_list.size());
    func_graph->set_output(ret_node);
    return func_graph;
  }
  FuncGraphPtr res_fg = std::make_shared<FuncGraph>();
  res_fg->set_flag(FUNC_GRAPH_FLAG_CORE, true);
  res_fg->set_flag(FUNC_GRAPH_FLAG_SPECIALIZE_PARAMETER, true);
  res_fg->debug_info()->set_name("reduce");

  AnfNodePtr fn_param = nullptr;
  std::size_t i = 0;
  fn_param = res_fg->add_parameter();
  i = 1;
  ArgsPairList arg_pairs;
  std::size_t size = args_abs_list.size();
  //The number of input parameters can only be 3 or 2
  //3: The first parameter is the function, the second parameter is the sequence, and the third parameter is the initial value.
  //2: The first parameter is the function, and the second parameter is the sequence.
  if(size != 3 && size != 2){
    MS_LOG(EXCEPTION) << "The Reduce operator must have two or three arguments, but got " << size << ".";
  }
  for (; i < size; ++i) {
    MS_LOG(DEBUG) << "GenerateFromTypes for elements from " << args_abs_list[i]->ToString() << ".";
    arg_pairs.push_back(std::make_pair(res_fg->add_parameter(), args_abs_list[i]));
  }

  res_fg->set_output(Make(res_fg, fn_param, arg_pairs));
  return res_fg;
}
}// namespace prim
}// namespace mindspore