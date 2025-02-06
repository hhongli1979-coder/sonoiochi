//
// Created by jojo on 25-2-6.
//

#include "include/common/pynative/common_utils.h"
#include "include/common/utils/convert_utils_py.h"
#include "abstract/abstract_value.h"
#include "ir/core_ops_primitive.h"
#include "ir/manager.h"
#include "utils/ms_context.h"
#include "include/common/debug/anf_ir_dump.h"

namespace mindspore {
namespace pynative {
namespace py = pybind11;

namespace {
void PlantTupleParam(const FuncGraphPtr &bprop_graph, const abstract::AbstractSequencePtr &abs_seq,
                     AnfNodePtrList *make_tuple, AnfNodePtrList *new_param) {
  MS_EXCEPTION_IF_NULL(bprop_graph);
  MS_EXCEPTION_IF_NULL(make_tuple);
  MS_EXCEPTION_IF_NULL(new_param);
  MS_EXCEPTION_IF_NULL(abs_seq);
  for (size_t i = 0; i < abs_seq->size(); ++i) {
    const auto &cur_abs = abs_seq->elements()[i];
    if (cur_abs->isa<abstract::AbstractSequence>()) {
      auto is_tuple = cur_abs->isa<abstract::AbstractTuple>();
      AnfNodePtrList cur_make_tuple_inputs;
      auto prim = is_tuple ? prim::kPrimMakeTuple : prim::kPrimMakeList;
      (void)cur_make_tuple_inputs.emplace_back(NewValueNode(prim));
      PlantTupleParam(bprop_graph, cur_abs->cast<abstract::AbstractSequencePtr>(), &cur_make_tuple_inputs, new_param);
      auto cur_make_tuple_node = bprop_graph->NewCNode(cur_make_tuple_inputs);
      AbstractBasePtrList cur_abstract_elements;
      (void)std::transform(cur_make_tuple_inputs.begin() + 1, cur_make_tuple_inputs.end(),
                           std::back_inserter(cur_abstract_elements), [](const auto &e) { return e->abstract(); });
      AbstractBasePtr cur_abstract;
      if (is_tuple) {
        cur_abstract = std::make_shared<abstract::AbstractTuple>(cur_abstract_elements);
      } else {
        cur_abstract = std::make_shared<abstract::AbstractList>(cur_abstract_elements);
      }
      cur_make_tuple_node->set_abstract(cur_abstract);
      (void)make_tuple->emplace_back(cur_make_tuple_node);
    } else if (cur_abs->isa<abstract::AbstractTensor>()) {
      auto plant_param = bprop_graph->add_parameter();
      plant_param->set_abstract(cur_abs);
      (void)make_tuple->emplace_back(plant_param);
      (void)new_param->emplace_back(plant_param);
    } else if (cur_abs->isa<abstract::AbstractDictionary>()) {
      // Support output type of tuple contains dict
      const auto &abs_dict = cur_abs->cast<abstract::AbstractDictionaryPtr>();
      abstract::AbstractBasePtrList local_key_abs_inputs;
      abstract::AbstractBasePtrList local_value_abs_inputs;
      for (const auto &element : abs_dict->elements()) {
        (void)local_key_abs_inputs.emplace_back(element.first);
        (void)local_value_abs_inputs.emplace_back(element.second);
      }
      auto key_param = bprop_graph->add_parameter();
      key_param->set_abstract(std::make_shared<abstract::AbstractTuple>(local_key_abs_inputs));
      auto value_param = bprop_graph->add_parameter();
      value_param->set_abstract(std::make_shared<abstract::AbstractTuple>(local_value_abs_inputs));
      (void)new_param->emplace_back(key_param);
      (void)new_param->emplace_back(value_param);
      // Add Makedict node as tuple element
      auto dict_node = bprop_graph->NewCNode({NewValueNode(prim::kPrimMakeDict), key_param, value_param});
      dict_node->set_abstract(abs_dict);
      (void)make_tuple->emplace_back(dict_node);
    } else {
      auto value = MakeValue(static_cast<int64_t>(0));
      auto value_node = NewValueNode(value);
      value_node->set_abstract(value->ToAbstract());
      (void)make_tuple->emplace_back(value_node);
    }
  }
}
}

void CommonUtils::ProcessTupleParam(const FuncGraphPtr &bprop_graph, size_t position) {
  auto bprop_params = bprop_graph->parameters();
  auto target_param = bprop_params[position];
  MS_EXCEPTION_IF_NULL(target_param);
  const auto &target_abstract = target_param->abstract();
  MS_EXCEPTION_IF_NULL(target_abstract);
  if (!target_abstract->isa<abstract::AbstractSequence>()) {
    MS_LOG(EXCEPTION) << "Get wrong param " << target_abstract->ToString();
  }
  const auto &abs_seq = target_abstract->cast<abstract::AbstractSequencePtr>();
  if (abs_seq->dynamic_len() && abs_seq->dynamic_len_element_abs() != nullptr) {
    return;
  }
  MS_LOG(DEBUG) << "Process tuple param " << target_abstract->ToString();
  auto it = std::find(bprop_params.begin(), bprop_params.end(), target_param);
  it = bprop_params.erase(it);
  AnfNodePtrList make_tuple{NewValueNode(prim::kPrimMakeTuple)};
  AnfNodePtrList new_param;
  PlantTupleParam(bprop_graph, abs_seq, &make_tuple, &new_param);
  (void)bprop_params.insert(it, new_param.begin(), new_param.end());
  bprop_graph->set_parameters(bprop_params);
  auto make_tuple_param = bprop_graph->NewCNode(make_tuple);
  AbstractBasePtrList cur_abstract_elements;
  (void)std::transform(make_tuple.begin() + 1, make_tuple.end(), std::back_inserter(cur_abstract_elements),
                       [](const auto &e) { return e->abstract(); });
  AbstractBasePtr cur_abstract = std::make_shared<abstract::AbstractTuple>(cur_abstract_elements);
  make_tuple_param->set_abstract(cur_abstract);
  auto manager = bprop_graph->manager();
  if (manager == nullptr) {
    manager = MakeManager({bprop_graph}, false);
  }
  MS_EXCEPTION_IF_NULL(manager);
  auto tr = manager->Transact();
  (void)tr.Replace(target_param, make_tuple_param);
  tr.Commit();
}

void CommonUtils::DumpGraphIR(const std::string &filename, const FuncGraphPtr &graph) {
#ifdef ENABLE_DUMP_IR
  auto context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context);
  if (context->CanDump(kIntroductory)) {
    DumpIR(filename, graph);
  }
#endif
}

void CommonUtils::ProcessDictParam(const FuncGraphPtr &bprop_graph, size_t position) {
  auto bprop_params = bprop_graph->parameters();
  auto target_param = bprop_params[position];
  MS_EXCEPTION_IF_NULL(target_param);
  const auto &target_abstract = target_param->abstract();
  MS_EXCEPTION_IF_NULL(target_abstract);
  if (!target_abstract->isa<abstract::AbstractDictionary>()) {
    MS_LOG(EXCEPTION) << "Get wrong param " << target_abstract->ToString();
  }
  MS_LOG(DEBUG) << "Process Dict param " << target_abstract->ToString();
  auto it = std::find(bprop_params.begin(), bprop_params.end(), target_param);
  it = bprop_params.erase(it);
  const auto &abs_dict = target_abstract->cast<abstract::AbstractDictionaryPtr>();
  abstract::AbstractBasePtrList local_key_abs_inputs;
  abstract::AbstractBasePtrList local_value_abs_inputs;
  for (size_t i = 0; i < abs_dict->size(); ++i) {
    (void)local_key_abs_inputs.emplace_back(abs_dict->elements()[i].first);
    (void)local_value_abs_inputs.emplace_back(abs_dict->elements()[i].second);
  }
  auto key_param = bprop_graph->add_parameter();
  key_param->set_abstract(std::make_shared<abstract::AbstractTuple>(local_key_abs_inputs));
  auto value_param = bprop_graph->add_parameter();
  value_param->set_abstract(std::make_shared<abstract::AbstractTuple>(local_value_abs_inputs));
  auto key_it = bprop_params.insert(it, value_param);
  (void)bprop_params.insert(key_it, key_param);
  bprop_graph->set_parameters(bprop_params);
  auto dict_node = bprop_graph->NewCNode({NewValueNode(prim::kPrimMakeDict), key_param, value_param});
  dict_node->set_abstract(abs_dict);
  auto manager = bprop_graph->manager();
  if (manager == nullptr) {
    manager = MakeManager({bprop_graph}, false);
  }
  auto tr = manager->Transact();
  (void)tr.Replace(target_param, dict_node);
  tr.Commit();
}

AbstractBasePtr CommonUtils::SetAbstractValueToAnyValue(const AbstractBasePtr &abs) {
  MS_EXCEPTION_IF_NULL(abs);
  if (abs->isa<abstract::AbstractTensor>()) {
    abs->set_value(kValueAny);
  } else if (abs->isa<abstract::AbstractTuple>() || abs->isa<abstract::AbstractList>()) {
    const auto &abs_seq = abs->cast<abstract::AbstractSequencePtr>();
    for (const auto &elem : abs_seq->elements()) {
      (void)SetAbstractValueToAnyValue(elem);
    }
  } else if (abs->isa<abstract::AbstractDictionary>()) {
    const auto &abs_dic = abs->cast<abstract::AbstractDictionaryPtr>();
    for (const auto &elem : abs_dic->elements()) {
      (void)SetAbstractValueToAnyValue(elem.first);
      (void)SetAbstractValueToAnyValue(elem.second);
    }
  }
  return abs;
}

ValuePtrList CommonUtils::FlattenTensorSeqInValueSeq(const ValuePtrList &v, bool only_flatten_tensor) {
  ValuePtrList outputs;
  for (const auto &item : v) {
    FlattenValueSeqArg(item, only_flatten_tensor, false, &outputs);
  }
  return outputs;
}

void CommonUtils::FlattenValueSeqArg(const ValuePtr &v, bool is_only_flatten_tensor_seq, bool is_filter_tensor,
                                     std::vector<ValuePtr> *flatten_v) {
  MS_EXCEPTION_IF_NULL(v);
  MS_EXCEPTION_IF_NULL(flatten_v);
  MS_LOG(DEBUG) << "Get is only flatten tensor seq " << is_only_flatten_tensor_seq;
  if (v->isa<tensor::BaseTensor>()) {
    (void)flatten_v->emplace_back(v);
  } else if (v->isa<ValueSequence>()) {
    const auto &v_vec = v->cast<ValueSequencePtr>()->value();
    if (v_vec.empty() && !is_filter_tensor) {
      MS_LOG(DEBUG) << "Get empty tuple value";
      (void)flatten_v->emplace_back(v);
      MS_LOG(DEBUG) << "Get empty value sequence";
      return;
    }
    if (is_only_flatten_tensor_seq && !v_vec.front()->isa<tensor::BaseTensor>()) {
      (void)flatten_v->emplace_back(v);
    } else {
      for (const auto &elem : v_vec) {
        FlattenValueSeqArg(elem, is_only_flatten_tensor_seq, is_filter_tensor, flatten_v);
      }
    }
  } else if (v->isa<ValueDictionary>()) {
    auto dic_v = v->cast<ValueDictionaryPtr>();
    for (const auto &elem : dic_v->value()) {
      FlattenValueSeqArg(elem.second, is_only_flatten_tensor_seq, is_filter_tensor, flatten_v);
    }
  } else if (!is_filter_tensor) {
    MS_LOG(DEBUG) << "Get not tensor value: " << v->ToString();
    (void)flatten_v->emplace_back(v);
  }
}
}  // namespace pynative
}  // namespace mindspore

