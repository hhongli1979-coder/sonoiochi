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
#include <typeinfo>
#include <type_traits>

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

enum InputArgsSize : size_t{kSequenceNoInit = 1,kSequenceAndInit = 2,kDictionaryReduceAndInit = 2};

enum IndexOfSquence : size_t{kSquenceFirstElemIndex = 0,kSquenceSecondElemIndex = 1};

enum SquenceSize : size_t{kNoneElem = 0,kOneElem = 1,kTwoElems = 2};

enum AgrsSize : size_t {kOneArg = 1,kTwoArgs = 2,kThreeArgs = 3};

// Template detached compilation, displaying the declaration template type.
template PrimitivePtr Reduce::GetPrimSquenceGetItem<ListPtr>();

template PrimitivePtr Reduce::GetPrimSquenceGetItem<TuplePtr>();

template AnfNodePtr Reduce::SequenceReduceNoInit<ListPtr>(size_t squence_size, const FuncGraphPtr &func_graph,
                                    const AnfNodePtr &fn_arg, const ArgsList &args);

template AnfNodePtr Reduce::SequenceReduceNoInit<TuplePtr>(size_t squence_size, const FuncGraphPtr &func_graph,
                                    const AnfNodePtr &fn_arg, const ArgsList &args);

template AnfNodePtr Reduce::SequenceReduce<ListPtr>(size_t squence_size, const FuncGraphPtr &func_graph,
                              const AnfNodePtr &fn_arg, const ArgsList &args);

template AnfNodePtr Reduce::SequenceReduce<TuplePtr>(size_t squence_size, const FuncGraphPtr &func_graph,
                              const AnfNodePtr &fn_arg, const ArgsList &args);   

template size_t Reduce::VerifyArgsAndGetElementsSize<TuplePtr>(const TuplePtr &type);

template size_t Reduce::VerifyArgsAndGetElementsSize<ListPtr>(const ListPtr &type);

template size_t Reduce::VerifyArgsAndGetElementsSize<DictionaryPtr>(const DictionaryPtr &type);

// Get the prim::kPrimListGetItem or prim::kPrimTupleGetItem based on the input type T.
template<typename T>
PrimitivePtr Reduce::GetPrimSquenceGetItem(){
  if(typeid(T) == typeid(ListPtr)){
    std::cout<<"GetPrimSquenceGetItem<ListPtr> called"<<std::endl;
    return prim::kPrimListGetItem;
  }else if(typeid(T) == typeid(TuplePtr)){
    std::cout<<"GetPrimSquenceGetItem<TuplePtr> called"<<std::endl;
    return prim::kPrimTupleGetItem;
  }else return nullptr;
}

//Verify argments and get the sequence size or dictionary size.
template<typename T>
size_t Reduce::VerifyArgsAndGetElementsSize(const T &type) {
// Reject template types other than tuples, lists and dictionaries.
    static_assert(
        std::is_same<T, TuplePtr>::value || 
        std::is_same<T, ListPtr>::value ||
        std::is_same<T, DictionaryPtr>::value,
        "The input type T must either be TuplePtr, ListPtr or DictionaryPtr."
    );
    size_t size = 0;
    //Get the sequence size.
    if constexpr (std::is_same<T, TuplePtr>::value || std::is_same<T, ListPtr>::value) {
        size = type->elements().size();
        if (type->dynamic_len()) {
            MS_LOG(EXCEPTION)<<"For 'reduce()', the dynamic length input is unsupported in graph mode";
        }
    //Get the dictionary size.
    } else if constexpr (std::is_same<T, DictionaryPtr>::value) {
        size = type->key_values().size();
    }
    return size;
}

//When use reduce() in dictionary,such as use reduce() in the tuple of dictionary's keys.
//DictionaryReduce() make the keys to be the tuple,and call the SequenceReduce() function.
AnfNodePtr Reduce::DictionaryReduce(const DictionaryPtr &type, const FuncGraphPtr &func_graph,const AnfNodePtr &fn_arg,
                                   const ArgsList &args){
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(type);
  size_t squence_size = VerifyArgsAndGetElementsSize<DictionaryPtr>(type);
  CNodePtr call_node = nullptr;
  //Get the dict parameter's keys,making the keys to be the tuple.
  //Now,call_node is a tuple of keys.
  call_node = func_graph->NewCNodeInOrder({NewValueNode(prim::kPrimDictGetKeys), args[0]});
  size_t args_size = args.size();
  ArgsList new_args;
  new_args.push_back(call_node);

  //Add a initial value to the tuple of keys,and into the SequenceReduce() function.
  if(args_size == kSequenceAndInit) {
    //auto tuple_node = func_graph->NewCNodeInOrder({NewValueNode(prim::kPrimDictGetKeys), args[1]});
    //new_args.push_back(func_graph->NewCNodeInOrder({NewValueNode(prim::kPrimTupleGetItem), tuple_node, 
                        //NewValueNode(SizeToLong(0))}));
    new_args.push_back(args[1]);
    return SequenceReduce<TuplePtr>(squence_size,func_graph,fn_arg,new_args);
  }

  //If the agrs have no initial value,call the SequenceReduceNoInit() function.
  return SequenceReduceNoInit<TuplePtr>(squence_size,func_graph,fn_arg,new_args);
}

// Tuples ans Lists without initial value.
// T is ListPtr or TuplePtr.
// Squence is List or Tuple.
template<typename T>
AnfNodePtr Reduce::SequenceReduceNoInit(size_t squence_size, const FuncGraphPtr &func_graph,
                                    const AnfNodePtr &fn_arg, const ArgsList &args){
  // Reject template types other than tuples and lists.
  static_assert(std::is_same<T, TuplePtr>::value || std::is_same<T, ListPtr>::value,
                "The input type T must either be TuplePtr or ListPtr.");
  MS_EXCEPTION_IF_NULL(func_graph);
  //Legitimacy verification of input arguments.
  if(squence_size == kNoneElem){
    MS_EXCEPTION(TypeError)<<"reduce() of empty sequence with no initial value";
  }
  CNodePtr call_node = nullptr;
  // Get the prim::kPrimListGetItem or prim::kPrimTupleGetItem based on the input type T.
  auto prim_squence_get_item = GetPrimSquenceGetItem<T>();
  // Tuple has only one element.
  if(squence_size == kOneElem){
    call_node = func_graph->NewCNodeInOrder({NewValueNode(prim_squence_get_item), 
                          args[0], NewValueNode(SizeToLong(0))});
  }else if(squence_size >= kTwoElems){
    call_node = func_graph->NewCNodeInOrder({NewValueNode(prim_squence_get_item), 
                          args[0], NewValueNode(SizeToLong(0))});
    for(size_t i = 1;i < squence_size;i++){
      std::vector<AnfNodePtr> inputs;
      inputs.push_back(fn_arg);
      inputs.push_back(call_node);
      inputs.push_back(func_graph->NewCNodeInOrder({NewValueNode(prim_squence_get_item), 
                          args[0], NewValueNode(SizeToLong(i))}));
      call_node = func_graph->NewCNodeInOrder(inputs);
    }
  }
  return call_node;
}


// Tuples ans Lists with initial value.
// T is ListPtr or TuplePtr.
// Squence is List or Tuple.
template<typename T>
AnfNodePtr Reduce::SequenceReduce(size_t seqence_size, const FuncGraphPtr &func_graph,
                              const AnfNodePtr &fn_arg, const ArgsList &args){
  // Reject template types other than tuples and lists.
  static_assert(std::is_same<T, TuplePtr>::value || std::is_same<T, ListPtr>::value,
                "The input type T must either be TuplePtr or ListPtr.");
  MS_EXCEPTION_IF_NULL(func_graph);
  //Legitimacy verification of input arguments.

  CNodePtr call_node = nullptr;
  // If sequence has no element, return the initial value.Such as reduce(lambda x,y:x+y,[],10),return 10.
  if(seqence_size == kNoneElem){
    return args[1];
  }
  // Get the prim::kPrimListGetItem or prim::kPrimTupleGetItem based on the input type T.
  auto prim_squence_get_item = GetPrimSquenceGetItem<T>();
  for(size_t i = 0;i < seqence_size;i++){
    std::vector<AnfNodePtr> inputs;
    inputs.push_back(fn_arg);
    // When dealing with the first sequence element, need to take out the first sequence element and do a binary operation with the initial value.
    if(i == kSquenceFirstElemIndex){
      inputs.push_back(args[1]);
      inputs.push_back(func_graph->NewCNodeInOrder({NewValueNode(prim_squence_get_item), 
                          args[0], NewValueNode(SizeToLong(i))}));;
      call_node = func_graph->NewCNodeInOrder(inputs);
    }else if(i >= kSquenceSecondElemIndex){
      inputs.push_back(call_node);
      inputs.push_back(func_graph->NewCNodeInOrder({NewValueNode(prim_squence_get_item), 
                          args[0], NewValueNode(SizeToLong(i))}));;
      call_node = func_graph->NewCNodeInOrder(inputs);
    }
  }
  return call_node;
}

//Based on the input type,call the corresponding SequenceReduce() or DictionaryReduce() function.
AnfNodePtr Reduce::Make(const FuncGraphPtr &func_graph, const AnfNodePtr &fn_arg, const ArgsList &args,const TypePtr &types_first) {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(types_first);
  //Get the input argments's size. 
  size_t args_size = args.size();
  auto args_first = args[0];
  auto id = types_first->type_id();
  //Determine if the incoming parameter has an initial value.
  if(args_size == kSequenceNoInit){
    switch(id){
      case kObjectTypeList:{
        auto type_list = std::static_pointer_cast<List>(types_first);
        return SequenceReduceNoInit<ListPtr>(VerifyArgsAndGetElementsSize(type_list), func_graph, fn_arg, args);
      }
      case kObjectTypeTuple:{
        auto type_tuple = std::static_pointer_cast<Tuple>(types_first);//转成tuple类型
        return SequenceReduceNoInit<TuplePtr>(VerifyArgsAndGetElementsSize(type_tuple), func_graph, fn_arg, args);
      }
      case kObjectTypeDictionary:{
        auto type_dict = std::static_pointer_cast<Dictionary>(types_first);
        return DictionaryReduce(type_dict, func_graph, fn_arg, args);
      }
      default:
        MS_EXCEPTION(TypeError) << "reduce() arg 2 must support iteration";
    }
  }else if(args_size == kSequenceAndInit){
    switch(id){
      case kObjectTypeList:{
        auto type_list = std::static_pointer_cast<List>(types_first);
        return SequenceReduce<ListPtr>(VerifyArgsAndGetElementsSize(type_list), func_graph, fn_arg, args);
      }
      case kObjectTypeTuple:{
        auto type_tuple = std::static_pointer_cast<Tuple>(types_first);
        return SequenceReduce<TuplePtr>(VerifyArgsAndGetElementsSize(type_tuple), func_graph, fn_arg, args);
      }
      case kObjectTypeDictionary:{
        auto type_dict = std::static_pointer_cast<Dictionary>(types_first);
        return DictionaryReduce(type_dict, func_graph, fn_arg, args);
      }
      default:
        MS_EXCEPTION(TypeError) << "reduce() arg 2 must support iteration";
    }
  }else{
    return nullptr;
  }
}

FuncGraphPtr Reduce::GenerateFromTypes(const TypePtrList &args_abs_list) {
  FuncGraphPtr res_fg = std::make_shared<FuncGraph>();
  res_fg->set_flag(FUNC_GRAPH_FLAG_CORE, true);
  res_fg->set_flag(FUNC_GRAPH_FLAG_SPECIALIZE_PARAMETER, true);
  res_fg->debug_info()->set_name("reduce");

  ArgsList args;
  AnfNodePtr fn_param = nullptr;
  fn_param = res_fg->add_parameter();
  std::size_t args_size = args_abs_list.size() - 1;
  //The number of input parameters can only be 3 or 2
  //3: The first parameter is the function, the second parameter is the sequence or the dictionary, and the third parameter is the initial value.
  //2: The first parameter is the function, and the second parameter is the sequence or the dictionary.
  if(size < kTwoArgs ) MS_EXCEPTION(TypeError) << "reduce expects at least 2 arguments, but got " << size;
  if(size > kThreeArgs ) MS_EXCEPTION(TypeError) << "reduce expects at most 3 arguments, but got " << size;
  for (std::size_t i = 1; i < size; ++i) {
    MS_LOG(DEBUG) << "GenerateFromTypes for elements from " << args_abs_list[i]->ToString() << ".";
    args.push_back(res_fg->add_parameter());
  }
  res_fg->set_output(Make(res_fg, fn_param, args, args_abs_list[1]));
  return res_fg;
}
}// namespace prim
}// namespace mindspore