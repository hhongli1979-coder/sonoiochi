/**
 * Copyright 2022-2022 Huawei Technologies Co., Ltd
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

#include "include/transform/graph_ir/ascend/df_convert.h"
#include "ops/state_ops.h"
#include "ops/array_ops.h"
#include "ops/elewise_calculation_ops.h"
#include "ops/math_ops.h"
#ifdef ENABLE_D
#include "ops/save_ops.h"
#endif

namespace mindspore {
namespace transform {
using ge::Operator;
using Variable = ge::op::Variable;
using Constant = ge::op::Constant;
using Assign = ge::op::Assign;
using Data = ge::op::Data;
using mindspore::transform::TransformUtil;
using std::make_shared;
using std::shared_ptr;
void DfGraphConvertor::InitLoopVar(std::vector<ge::Operator> *init_input) {
  MS_EXCEPTION_IF_NULL(init_input);
  if (this->training_) {
    GeTensorDesc desc(GeShape(), ge::FORMAT_NCHW, ge::DT_INT64);
    auto var_iter_num = std::make_shared<Variable>("npu_runconfig/iterations_per_loop");
    auto var_loop_cond = std::make_shared<Variable>("npu_runconfig/loop_cond");
    auto var_one = std::make_shared<Variable>("npu_runconfig/one");
    auto var_zero = std::make_shared<Variable>("npu_runconfig/zero");
    (void)var_iter_num->update_output_desc_y(desc);
    (void)var_loop_cond->update_output_desc_y(desc);
    (void)var_one->update_output_desc_y(desc);
    (void)var_zero->update_output_desc_y(desc);
    vars_["npu_runconfig/iterations_per_loop"] = make_shared<OpGen<Operator>>(var_iter_num);
    vars_["npu_runconfig/loop_cond"] = make_shared<OpGen<Operator>>(var_loop_cond);
    vars_["npu_runconfig/one"] = make_shared<OpGen<Operator>>(var_one);
    vars_["npu_runconfig/zero"] = make_shared<OpGen<Operator>>(var_zero);

    int64_t value = 0;
    auto const_iter_num = std::make_shared<Constant>("const/npu_runconfig/iterations_per_loop");
    if (ConfigManager::GetInstance().dataset_mode() == DS_SINK_MODE) {
      value = ConfigManager::GetInstance().iter_num();
    } else {
      MS_LOG(INFO) << "Run with normal(non-sink) mode, the iterator number will always be 1";
      ConfigManager::GetInstance().ResetIterNum();
    }
    value -= 1;  // iteration start from 0, the max iteration number for n loop should be n-1
    (void)const_iter_num->set_attr_value(GeTensor(desc, reinterpret_cast<uint8_t *>(&value), sizeof(int64_t)));

    auto const_loop_cond = std::make_shared<Constant>("const/npu_runconfig/loop_cond");
    value = 0;
    (void)const_loop_cond->set_attr_value(GeTensor(desc, reinterpret_cast<uint8_t *>(&value), sizeof(int64_t)));

    auto const_one = std::make_shared<Constant>("const/npu_runconfig/one");
    value = 1;
    (void)const_one->set_attr_value(GeTensor(desc, reinterpret_cast<uint8_t *>(&value), sizeof(int64_t)));

    auto const_zero = std::make_shared<Constant>("const/npu_runconfig/zero");
    value = 0;
    (void)const_zero->set_attr_value(GeTensor(desc, reinterpret_cast<uint8_t *>(&value), sizeof(int64_t)));

    (void)const_iter_num->update_output_desc_y(desc);
    (void)const_loop_cond->update_output_desc_y(desc);
    (void)const_one->update_output_desc_y(desc);
    (void)const_zero->update_output_desc_y(desc);

    auto assign_iter_num = std::make_shared<Assign>("assign/npu_runconfig/iterations_per_loop");
    (void)assign_iter_num->set_input_ref(*var_iter_num).set_input_value(*const_iter_num);
    auto assign_loop_cond = std::make_shared<Assign>("assign/npu_runconfig/loop_cond");
    (void)assign_loop_cond->set_input_ref(*var_loop_cond).set_input_value(*const_loop_cond);
    auto assign_one = std::make_shared<Assign>("assign/npu_runconfig/one");
    (void)assign_one->set_input_ref(*var_one).set_input_value(*const_one);
    auto assign_zero = std::make_shared<Assign>("assign/npu_runconfig/zero");
    (void)assign_zero->set_input_ref(*var_zero).set_input_value(*const_zero);

    init_input->push_back(*var_iter_num);
    init_input->push_back(*var_loop_cond);
    init_input->push_back(*var_one);
    init_input->push_back(*var_zero);
    init_ops_.push_back(var_iter_num);
    init_ops_.push_back(var_loop_cond);
    init_ops_.push_back(var_one);
    init_ops_.push_back(var_zero);
    init_ops_.push_back(const_iter_num);
    init_ops_.push_back(const_loop_cond);
    init_ops_.push_back(const_one);
    init_ops_.push_back(const_zero);
    init_ops_.push_back(assign_iter_num);
    init_ops_.push_back(assign_loop_cond);
    init_ops_.push_back(assign_one);
    init_ops_.push_back(assign_zero);
  }
}

void DfGraphConvertor::SetupParamInitSubGraph(const TensorOrderMap &tensors, std::vector<ge::Operator> *init_input) {
  DfGraphPtr init_graph = std::make_shared<DfGraph>("init");
  std::vector<AnfNodePtr> nodes = GetOrderedCNodes(anf_graph_);

  for (auto &it : nodes) {
    MS_EXCEPTION_IF_NULL(it);
    if (it->isa<ValueNode>()) {
      if (IsValueNode<SymbolicKeyInstance>(it)) {
        auto symbolic = GetValueNode<SymbolicKeyInstancePtr>(it);
        auto name = std::static_pointer_cast<Parameter>(symbolic->node())->name();
        auto iter = vars_.find(name);  // get corresponding variable op
        if (iter != vars_.end()) {
          op_cache_[it] = iter->second;
          compute_sout_ << op_draw_name_[params_[name]] << " -> " << op_draw_name_[it] << "[style=\"dotted\"]" << endl;
        }
      } else if (IsValueNode<RefKey>(it)) {
        auto refkey = GetValueNode<StringImmPtr>(it);
        MS_EXCEPTION_IF_NULL(refkey);
        auto name = refkey->value();
        auto iter = vars_.find(name);  // get corresponding variable op
        if (iter != vars_.end()) {
          op_cache_[it] = iter->second;
          compute_sout_ << op_draw_name_[params_[name]] << " -> " << op_draw_name_[it] << "[style=\"dotted\"]" << endl;
        }
      }
    }
  }

  for (auto &it : tensors) {
    if (vars_.find(it.first) == vars_.end()) {
      MS_LOG(WARNING) << "Init parameter " << it.first << " didn't appear in graph.";
      vars_[it.first] = nullptr;
    }
  }

  // set up init sub graph
  if (init_input->size()) {
    // init sub graph needs no input
    MS_LOG(INFO) << "Build data init subgraph.";
    (void)init_graph->SetInputs(*init_input);
    this->init_graph_ = make_shared<GraphGen<DfGraph>>(init_graph);
  } else {
    this->init_graph_ = nullptr;
  }
}

void DfGraphConvertor::MakeDatasetHandler(const std::string &name, const size_t &input_idx, const AnfNodePtr &it) {
  MS_LOG(INFO) << "The " << name << " is the " << input_idx << "(st/nd/th) input";
  if (ConfigManager::GetInstance().dataset_mode() == DS_SINK_MODE) {
    auto getnext_idx = static_cast<int64_t>(input_idx);
    DatasetGraphParam param = ConfigManager::GetInstance().dataset_param();
    if (!param.input_indexes().empty() && input_idx <= param.input_indexes().size()) {
      getnext_idx = param.input_indexes()[input_idx] - 1;  // input_idx start from 0.
      MS_LOG(INFO) << "remap input_index:" << input_idx << " to getnext_index:" << getnext_idx << ".";
    }
    // use iterator_getnext op with output_name instead of data op in BuildGraph.
    if (dataset_iter_getnext_ != nullptr) {
      out_handle_cache_[it] = OutHandler(dataset_iter_getnext_, "y" + std::to_string(getnext_idx));
    }
  }
}

void DfGraphConvertor::SetupBroadcast(const std::shared_ptr<HcomBroadcast> &broadcast,
                                      const std::vector<GeTensorDesc> &broadcast_desc,
                                      const DfGraphPtr &broadcast_graph, std::vector<ge::Operator> broadcast_input) {
  MS_LOG(INFO) << "build broadcast subgraph";
  if (broadcast_desc.size() != broadcast_input.size()) {
    MS_LOG(EXCEPTION) << "Desc number of BroadCast is not equal to number of Input";
  }
  (void)broadcast->create_dynamic_input_x(static_cast<unsigned int>(broadcast_input.size()));
  (void)broadcast->create_dynamic_output_y(static_cast<unsigned int>(broadcast_desc.size()));
  for (unsigned int i = 0; i < broadcast_input.size(); i++) {
    (void)broadcast->set_dynamic_input_x(i, broadcast_input[i]);
    (void)broadcast->update_dynamic_output_desc_y(i, broadcast_desc[i]);
  }
  (void)broadcast_graph->SetInputs(broadcast_input);
  this->broadcast_graph_ = make_shared<GraphGen<DfGraph>>(broadcast_graph);
}

// convert all parameter need initialize to variable
DfGraphConvertor &DfGraphConvertor::InitParam(const TensorOrderMap &tensors) {
  size_t input_idx = 0;
  if (error_ != SUCCESS) {
    return *this;
  }
  if (anf_graph_ == nullptr || anf_graph_->output() == nullptr) {
    error_ = INVALID_ARGUMENT;
    MS_LOG(ERROR) << "Invalid AnfGraph in InitParam.";
    return *this;
  }

  // Processing input with MakeDatasetHandler
  for (auto &it : anf_graph_->parameters()) {
    auto op_itor = op_cache_.find(it);  // converted node
    if (it->isa<Parameter>() && op_itor != op_cache_.end()) {
      string name = std::static_pointer_cast<Parameter>(it)->name();
      auto tensor_itor = tensors.find(name);  // in init value map
      if (tensor_itor == tensors.end()) {
        MakeDatasetHandler(name, input_idx, it);
        input_idx++;
      }
    }
  }
  InitParamWithData(tensors);
  init_sout_ << "}" << endl;
  return *this;
}

void DfGraphConvertor::InitParamWithData(const TensorOrderMap &tensors) {
  int index = 0;
  std::vector<Operator> init_input;
  for (auto it : tensors) {
    std::string name = it.first;
    auto node_itor = params_.find(name);
    // if name not in params_, create a node in graph
    if (node_itor == params_.end()) {
      MS_LOG(WARNING) << name << " is not in params, and create a new node.";
      ParameterPtr param = std::make_shared<Parameter>(nullptr);
      name = name + "_temp";
      param->set_name(name);
      (void)ConvertParameter(param);
      node_itor = params_.find(name);
    }
    auto node = node_itor->second;
    auto op_itor = op_cache_.find(node);
    if (op_itor == op_cache_.end()) {
      MS_LOG(EXCEPTION) << "Can not find op for node " << node->ToString() << ".";
    }
    auto adpt = FindAdapter(kNameParam, training_);
    if (adpt == nullptr) continue;
    auto param_op = adpt->Generate(name + "_data");
    MS_LOG(INFO) << "Add parameter " << name << " as input, index " << index << ".";

    if (!training_) {
      auto adpt_const = FindAdapter(kNameConst, training_);
      if (adpt_const == nullptr) continue;
      auto const_op = adpt_const->Generate(name + "_const");
      (void)adpt_const->SetAttr(const_op, "value", it.second);

      auto const_op_desc = TransformUtil::GetGeTensorDesc(it.second->shape_c(), it.second->data_type(), kOpFormat_NCHW);
      if (const_op_desc == nullptr) {
        MS_LOG(WARNING) << "Create variable " << name << " output descriptor failed!";
        continue;
      }
      auto real_op = GetRealOpPtr<Operator>(const_op);
      (void)std::static_pointer_cast<Constant>(real_op)->update_output_desc_y(*const_op_desc);
      const_op_to_value_[real_op] = it.second;
      vars_[name] = const_op;
      op_itor->second = const_op;
      continue;
    }

    // create tensor descriptor for output descriptor
    auto desc = TransformUtil::GetGeTensorDesc(it.second->shape_c(), it.second->data_type(), kOpFormat_NCHW);
    if (desc == nullptr) {
      MS_LOG(ERROR) << "Create variable " << name << " output descriptor failed!";
      continue;
    }

    // we need three variable ops for each graph with same name
    // build init subgraph
    if (it.second->is_init() == 0) {
      auto real_param = GetRealOpPtr<Operator>(param_op);
      (void)std::static_pointer_cast<Data>(real_param)->set_attr_index(index++);
      auto init_var = std::make_shared<Variable>(name);
      auto assign_op = std::make_shared<Assign>("assign_" + name);
      (void)init_var->update_output_desc_y(*desc);
      (void)assign_op->set_input_ref(*init_var).set_input_value(*real_param);
      init_input.push_back(*init_var);
      init_ops_.push_back(real_param);
      init_ops_.push_back(assign_op);
      init_ops_.push_back(init_var);
    }

    auto variable = std::make_shared<Variable>(name);
    (void)variable->update_output_desc_y(*desc);
    // do not use read variable while variable sink
    MS_LOG(DEBUG) << "InitParam, op_name = " << name << ", var = " << variable->GetName() << ".";
    auto base_var = make_shared<OpGen<Operator>>(variable);
    op_itor->second = base_var;  // replace parameter with variable
    vars_[name] = base_var;      // prevent the variable operator from being freed
    DrawParamInitSubGraph(name, node);
  }
  InitLoopVar(&init_input);
  SetupParamInitSubGraph(tensors, &init_input);
}

#if (defined ENABLE_D)
void DfGraphConvertor::BuildSaveCheckpointGraph() {
  std::vector<Operator> graph_inputs;
  ge::op::Save save_op("save_parms");
  int save_op_is_active = 0;
  size_t index = 0;
  string name;

  auto count_size = std::count_if(vars_.begin(), vars_.end(), [](const auto &it) {
    return LongToUlong(it.second == nullptr || it.first.find("/") != std::string::npos);
  });

  (void)save_op.create_dynamic_input_tensors(static_cast<uint32_t>(vars_.size() - static_cast<size_t>(count_size)));

  // for each "parameter" in anf graph excluding "input"
  for (const auto &it : vars_) {
    name = it.first;
    if (it.second == nullptr || name.find("/") != std::string::npos) continue;
    Variable variable(name);
    auto it_op = GetRealOpPtr<Operator>(it.second);
    (void)variable.update_output_desc_y(it_op->GetOutputDesc(0));
    (void)save_op.set_dynamic_input_tensors(static_cast<uint32_t>(index++), variable);

    graph_inputs.push_back(variable);

    if (save_op_is_active == 0) {
      checkpoint_sout_ << "op_save" << &save_op << "[label=<";
      checkpoint_sout_ << "<table border='1' cellborder='1'>" << endl;
      checkpoint_sout_ << "<tr><td port='1'>tensor</td></tr>" << endl;
      checkpoint_sout_ << "<tr><td colspan=\"1\">"
                       << "\"saveop"
                       << "\"</td></tr>" << endl;
      checkpoint_sout_ << "</table>> shape=plaintext]" << endl;
    }

    checkpoint_sout_ << "param" << it_op << "[shape=octagon, label=\"" << name << "\"]" << endl;

    checkpoint_sout_ << "param" << it_op << "->"
                     << "op_save" << &save_op << ":1" << endl;
    save_op_is_active = 1;
  }
  if (save_op_is_active) {
    std::vector<Operator> graph_output;
    graph_output.emplace_back(save_op);
    DfGraphPtr checkpoint_graph = std::make_shared<DfGraph>("checkpoint");
    (void)checkpoint_graph->SetInputs(graph_inputs);
    (void)checkpoint_graph->SetOutputs(graph_output);
    this->save_ckp_graph_ = make_shared<GraphGen<DfGraph>>(checkpoint_graph);
  } else {
    this->save_ckp_graph_ = nullptr;
  }

  checkpoint_sout_ << "}" << endl;
  return;
}
#endif

DfGraphConvertor &DfGraphConvertor::GenerateBroadcastGraph(const TensorOrderMap &tensors) {
  if (error_ != SUCCESS) {
    return *this;
  }
  if (anf_graph_ == nullptr || anf_graph_->output() == nullptr) {
    error_ = INVALID_ARGUMENT;
    MS_LOG(ERROR) << "Invalid AnfGraph in Generate broadcast graph";
    return *this;
  }

  DfGraphPtr broadcast_graph = std::make_shared<DfGraph>("broadcast");
  // collect the operators create for broadcast sub graph, in order to avoid auto release
  std::vector<Operator> broadcast_input;
  std::vector<GeTensorDesc> broadcast_desc;
  auto broadcast = std::make_shared<HcomBroadcast>("broadcast_parameter");
  (void)broadcast->set_attr_root_rank(0);
  (void)broadcast->set_attr_group("hccl_world_group");
  broadcast_ops_.push_back(broadcast);

  // find every parameter, build broadcast subgraph (or initialize the parameter with constant)
  for (auto &it : anf_graph_->parameters()) {
    auto op_itor = op_cache_.find(it);  // converted node
    if (it->isa<Parameter>() && op_itor != op_cache_.end()) {
      string name = std::static_pointer_cast<Parameter>(it)->name();
      auto tensor_itor = tensors.find(name);  // in init tensor map
      if (tensor_itor != tensors.end()) {
        auto tensor = tensor_itor->second;
        auto shape_ge = tensor->shape_c();

        // create tensor descriptor for output descriptor
        auto desc = TransformUtil::GetGeTensorDesc(shape_ge, tensor->data_type(), kOpFormat_NCHW);
        if (desc == nullptr) {
          MS_LOG(ERROR) << "Create variable " << name << " output descriptor failed!";
          continue;
        }

        // build broadcast subgraph
        if (distribute_) {
          auto broadcast_var = std::make_shared<Variable>(name);
          (void)broadcast_var->update_output_desc_y(*desc);
          broadcast_input.push_back(*broadcast_var);
          broadcast_desc.push_back(*desc);
          broadcast_ops_.push_back(broadcast_var);
        }
      }
    }
  }

  // set up broadcast sub graph
  if (!broadcast_input.empty()) {
    SetupBroadcast(broadcast, broadcast_desc, broadcast_graph, broadcast_input);
  } else {
    this->broadcast_graph_ = nullptr;
  }
  return *this;
}

DfGraphConvertor &DfGraphConvertor::GenerateCheckpointGraph() {
  if (error_ != SUCCESS) {
    MS_LOG(ERROR) << "Generate checkpoint graph failed, found error code " << error_ << ".";
    return *this;
  }
  if (anf_graph_ == nullptr || anf_graph_->output() == nullptr) {
    error_ = INVALID_ARGUMENT;
    MS_LOG(ERROR) << "Invalid AnfGraph in GenerateCheckpointGraph";
    return *this;
  }
#ifdef ENABLE_D
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  if (ms_context->backend_policy() == "ge") {
    BuildSaveCheckpointGraph();
    // Restoring from checkpoint file is done by pyfront, not in graph now.
  }
#endif
  return *this;
}

DfGraphConvertor &DfGraphConvertor::ConvertAllNode() {
  GraphConvertor::ConvertAllNode();
  // Create dataset iterator and iterator_getnext node
  if (ConfigManager::GetInstance().dataset_mode() == DS_SINK_MODE) {
    DatasetGraphParam param = ConfigManager::GetInstance().dataset_param();
    MS_LOG(INFO) << "Dataset param is " << param.ToString() << ".";
    // GetNext
    auto iter_getnext_op = make_shared<ge::op::GetNext>("get_next_tmp");
    std::vector<enum ge::DataType> getnext_types;
    const auto &origin_ge_types = param.ge_types();
    (void)std::transform(
      origin_ge_types.begin(), origin_ge_types.end(), std::back_inserter(getnext_types),
      [](int64_t t_num) -> enum ge::DataType { return static_cast<enum ge::DataType>(t_num); });
    (void)iter_getnext_op->set_attr_output_types(getnext_types);
    (void)iter_getnext_op->set_attr_output_shapes(param.shapes());
    (void)iter_getnext_op->set_attr_channel_name(param.queue_name());

    // save iter_getnext_op for later use
    dataset_iter_getnext_ = make_shared<OpGen<Operator>>(iter_getnext_op);
  }

  // return the data flow graph
  return *this;
}

void DfGraphConvertor::TraceOutputFromTupleGetItem(const AnfNodePtr &anf_out) {
  auto it = out_handle_cache_.find(anf_out);
  if (it != out_handle_cache_.end()) {
    OutHandler handle = it->second;
    auto op = handle.op;
    if (op != nullptr) {
      auto real_op = GetRealOpPtr<Operator>(op);
      MS_EXCEPTION_IF_NULL(real_op);
      MS_LOG(INFO) << "op name: " << real_op->GetName() << ", op type: " << real_op->GetOpType()
                   << ", out_name: " << handle.out;
      (void)graph_outputs_.emplace_back(op, handle.out);
    } else {
      MS_LOG(EXCEPTION) << "tuple_getitem: " << anf_out->fullname_with_scope() << " is not converted";
    }
  } else {
    // invalid tuple_getitem e.g. tuple_getitem(tuple_getitem())/tuple_getitem(depend())/tuple_getitem(make_tuple())
    MS_LOG(WARNING) << "Invalid tuple_getitem: " << anf_out->fullname_with_scope();
  }
}

void DfGraphConvertor::TraceOutput(const AnfNodePtr node) {
  MS_EXCEPTION_IF_NULL(node);
  AnfNodePtr anf_out = node;
  AnfNodePtr pre_node = nullptr;

  // Trace value node
  if (node->isa<ValueNode>()) {
    auto op = Convert(anf_out);
    if (op != nullptr) {
      (void)graph_outputs_.emplace_back(op, "");
      AddGraphConstInput(op);
    }
    return;
  }

  // Trace Parameter node
  TraceOutputFromParameter(anf_out);
  // Then trace cnode
  if (!node->isa<CNode>()) {
    return;
  }

  // trace tuple_getitem
  while (anf_out->isa<CNode>() && IsPrimitiveCNode(anf_out, prim::kPrimTupleGetItem)) {
    pre_node = anf_out;
    anf_out = anf_out->cast<CNodePtr>()->input(1);
  }
  // trace every element of make_tuple
  auto c = anf_out->cast<CNodePtr>();
  std::string name = "";
  if (anf_out->isa<CNode>()) {
    name = GetCNodeTargetFuncName(c);
  }

  if (name == "MakeTuple") {
    for (unsigned int i = 1; i < c->inputs().size(); i++) {
      TraceOutput(c->input(i));
    }
  } else if (name == prim::kPrimDepend->name()) {
    if (c->inputs().size() < 3) {  // "Depend" primitive have 3 inputs
      MS_LOG(EXCEPTION) << "length of inputs is " << c->inputs().size() << ", which is less than 3";
    }
    TraceOutput(c->input(1));
  } else if (name == prim::kTupleGetItem) {
    TraceOutputFromTupleGetItem(anf_out);
  } else {
    // add outputs
    auto op = Convert(anf_out);
    std::string index;
    if (op != nullptr) {
      if ((pre_node != nullptr) && IsPrimitiveCNode(pre_node, prim::kPrimTupleGetItem)) {
        auto item = out_handle_cache_.find(pre_node);
        if (item != out_handle_cache_.end()) {
          index = item->second.out;
        } else {
          MS_LOG(WARNING) << "Can't get operator: " << anf_out->fullname_with_scope() << " 's output item";
        }
      }
      MS_LOG(INFO) << "Add graph output: " << anf_out->fullname_with_scope() << ":" << index;
      (void)graph_outputs_.emplace_back(op, index);
    }
  }
}

void DfGraphConvertor::TraceOutputFromParameter(const AnfNodePtr &anf_out) {
  MS_EXCEPTION_IF_NULL(anf_out);
  if (!anf_out->isa<Parameter>()) {
    return;
  }
  MS_LOG(INFO) << "Add graph output: " << anf_out->fullname_with_scope();
  auto params = anf_graph_->parameters();

  if (IsAfterGraph()) {
    auto idx = std::find(params.begin(), params.end(), anf_out) - params.begin();
    auto idx_cond = prev_after_cond_map_[idx];
    OutHandler handle;
    if (bypass_node_prev_handle_cache_.find(idx_cond) != bypass_node_prev_handle_cache_.end()) {
      handle = bypass_node_prev_handle_cache_[idx_cond];
      if (handle.node == nullptr) {
        MS_LOG(INFO) << "there is  a nullptr in TraceOutputFromParameter ";
      }
    } else {
      auto idx_out = prev_cond_to_while_out_index_[idx_cond];
      handle = while_output_handle_cache_[prev_while_node_]->at(idx_out);
    }
    auto handle_op = GetRealOpPtr<Operator>(handle.op);
    MS_EXCEPTION_IF_NULL(handle_op);
    MS_LOG(INFO) << "op name: " << handle_op->GetName() << ", op type: " << handle_op->GetOpType()
                 << ", out_name: " << handle.out;
    (void)graph_outputs_.emplace_back(handle.op, handle.out);
    return;
  }
  auto it = out_handle_cache_.find(anf_out);
  if (it != out_handle_cache_.end()) {
    // For dataset graph mode, input parameter is converted to a "iterator_get_next:yn" OutHandler.
    OutHandler handle = it->second;
    auto op = handle.op;
    auto handle_op = GetRealOpPtr<Operator>(handle.op);
    MS_EXCEPTION_IF_NULL(handle_op);
    MS_LOG(INFO) << "op name: " << handle_op->GetName() << ", op type: " << handle_op->GetOpType()
                 << ", out_name: " << handle.out;
    (void)graph_outputs_.emplace_back(op, handle.out);
  } else {
    // common parameter case
    auto op = Convert(anf_out);
    if (op != nullptr) {
      auto real_op = GetRealOpPtr<Operator>(op);
      MS_EXCEPTION_IF_NULL(real_op);
      MS_LOG(INFO) << "op name: " << real_op->GetName() << ", op type: " << real_op->GetOpType();
      (void)graph_outputs_.emplace_back(op, "");
    }
  }
  return;
}

void SetupDatasetIterGetNextNode(const BaseOpPtr &op) {
  if (ConfigManager::GetInstance().dataset_mode() == DS_SINK_MODE) {
    DatasetGraphParam param = ConfigManager::GetInstance().dataset_param();
    size_t output_num = param.ge_types().size();
    MS_LOG(INFO) << "Set iterator_getnext op's output num = " << output_num << ".";
    // set iterator_getnext op's output num
    auto real_op = GetRealOpPtr<Operator>(op);
    shared_ptr<ge::op::GetNext> iter_getnext = std::static_pointer_cast<ge::op::GetNext>(real_op);
    (void)iter_getnext->create_dynamic_output_y(static_cast<unsigned int>(output_num));

    for (uint32_t i = 0; i < output_num; i++) {
      ge::TensorDesc desc(GeShape(param.shapes()[i]), ge::FORMAT_NCHW, (ge::DataType)param.ge_types()[i]);
      // we don't SetRealDimCnt here since GE do not use this output's real-dim
      (void)iter_getnext->update_dynamic_output_desc_y((i), desc);
    }
  }
  return;
}

std::vector<Operator> DfGraphConvertor::GetWhileBodyOutputs() {
  std::vector<Operator> outputs;

  const auto &node = anf_graph_->get_return()->input(1);
  AnfNodePtr real_ret = node;
  while (real_ret->isa<CNode>() && GetCNodeTargetFuncName(real_ret->cast<CNodePtr>()) == prim::kPrimDepend->name()) {
    real_ret = real_ret->cast<CNodePtr>()->input(1);
  }

  // skip input of UMonad, IOMonad
  if (HasAbstractUMonad(real_ret) || HasAbstractIOMonad(real_ret)) {
    return outputs;
  }

  // skip input of the None, UpdateState
  if (IsValueNode<None>(real_ret) || IsPrimitiveCNode(real_ret, prim::kPrimUpdateState)) {
    return outputs;
  }

  if (IsPrimitiveCNode(real_ret, prim::kPrimLoad)) {
    real_ret = ParseLoadInput(real_ret->cast<CNodePtr>());
  }

  if (!real_ret->isa<CNode>()) {
    return outputs;
  }

  auto c_node = real_ret->cast<CNodePtr>();

  auto in0 = c_node->input(0)->cast<CNodePtr>();
  std::vector<AnfNodePtr> inputs(in0->inputs().begin() + kInputOffset, in0->inputs().end());
  size_t partial_input_size = inputs.size();

  std::copy(c_node->inputs().begin() + 1, c_node->inputs().end(), std::back_inserter(inputs));

  for (size_t i = 0; i < inputs.size(); i++) {
    auto j = inputs[i];
    CNodePtr cur = nullptr;
    if (i < partial_input_size) {
      cur = in0;
    } else {
      cur = c_node;
    }
    j = GetRealInputNode(cur, j);
    if (j == nullptr) {
      continue;
    }

    if (j->isa<Parameter>()) {
      size_t idx = find(inputs_.begin(), inputs_.end(), j) - inputs_.begin();
      auto idx_cond = body_cond_map_[idx];
      if (while_used_input_index_.find(idx_cond) == while_used_input_index_.end() ||
          while_const_input_index_.find(idx_cond) != while_const_input_index_.end()) {
        continue;
      }
      outputs.push_back(*GetRealOpPtr<Operator>((subgraph_input_cache_[idx])));
    } else {
      outputs.push_back(*GetRealOpPtr<Operator>(Convert(j)));
    }
  }
  MS_LOG(DEBUG) << "get while body outputs size: " << outputs.size();
  return outputs;
}

std::shared_ptr<std::vector<Operator>> DfGraphConvertor::GetWhileSubGraphInput() {
  std::shared_ptr<std::vector<Operator>> graph_in = std::make_shared<std::vector<Operator>>();
  subgraph_input_cache_.clear();
  size_t i = 0;
  OperatorPtr op = nullptr;
  ParamIndexMap cond_body;
  std::string name_app = "_in_cond";
  if (graph_type_ == GraphType::kBody) {
    name_app = "_in_body";
    for (auto &p : body_cond_map_) {
      cond_body[p.second] = p.first;
    }
  }
  BaseOpPtr base_op = nullptr;
  for (auto &idx : while_used_input_index_) {
    if (while_const_input_index_.find(idx) == while_const_input_index_.end()) {
      op = std::make_shared<Data>();
      (void)std::static_pointer_cast<Data>(op)->set_attr_index(i);
      base_op = make_shared<OpGen<Operator>>(op);
      i++;
    } else {
      auto temp = while_const_input_index_[idx].op;
      auto real_temp = GetRealOpPtr<Operator>(temp);
      auto name = real_temp->GetName();
      auto value = const_op_to_value_[real_temp];
      MS_EXCEPTION_IF_NULL(value);
      auto adpt_const = FindAdapter(kNameConst, training_);
      if (adpt_const == nullptr) continue;
      name += name_app;
      base_op = adpt_const->Generate(name);
      (void)adpt_const->SetAttr(base_op, "value", value);
      auto const_op_desc = TransformUtil::GetGeTensorDesc(value->shape_c(), value->data_type(), kOpFormat_NCHW);
      if (const_op_desc == nullptr) {
        MS_LOG(WARNING) << "Create variable " << name << " output descriptor failed!";
        continue;
      }
      op = GetRealOpPtr<Operator>(base_op);
      (void)std::static_pointer_cast<Constant>(op)->update_output_desc_y(*const_op_desc);
    }
    graph_in->push_back(*op);
    if (graph_type_ == GraphType::kCond) {
      subgraph_input_cache_[idx] = base_op;
    } else if (graph_type_ == GraphType::kBody) {
      subgraph_input_cache_[cond_body[idx]] = base_op;
    }
  }
  MS_LOG(DEBUG) << "created " << subgraph_input_cache_.size() << " data node "
                << " in graph: " << anf_graph_->ToString();
  return graph_in;
}

void DfGraphConvertor::BuildWhileSubGraph() {
  // set up dependencies
  MS_LOG(DEBUG) << "begin to build graph: " << anf_graph_->ToString();
  MS_LOG(DEBUG) << "set up dependencies";

  std::vector<Operator> graph_in = *GetWhileSubGraphInput();
  auto nodes = GetOrderedCNodes(anf_graph_, while_cond_node_);

  auto iter = std::find_if(nodes.begin(), nodes.end(), [](const AnfNodePtr &it) {
    if (IsPartialSuccNode(it) && IsWhileNode(it)) {
      return true;
    }
    return false;
  });
  if (iter != nodes.end()) {
    call_node_in_while_body_ = *iter;
  }
  AnfNodePtr real_ret = anf_graph_->get_return()->input(1);
  while (real_ret->isa<CNode>() && GetCNodeTargetFuncName(real_ret->cast<CNodePtr>()) == prim::kPrimDepend->name()) {
    real_ret = real_ret->cast<CNodePtr>()->input(1);
  }
  for (auto &it : nodes) {
    if (it->isa<CNode>() && IsCaseNode(it->cast<CNodePtr>())) {
      auto node = it->cast<CNodePtr>();
      MS_EXCEPTION_IF_NULL(node);
      auto input = node->input(0);
      MS_EXCEPTION_IF_NULL(input);
      auto cinput = input->cast<CNodePtr>();
      GetCaseNodeInput(node, cinput);
    }
  }
  // update tuple_out_handle_cache_
  UpdateTupleOutCache();

  for (auto &it : nodes) {
    if (it == real_ret || HasAbstractMonad(it)) {
      continue;
    }
    SetNodeInput(it);
    SetSubgraph(it);
    SetOpControlInput(it);
    UpdateOpDesc(it);
  }
  MS_LOG(DEBUG) << "trace output";
  std::vector<Operator> graph_out;
  auto graph_name = TransformUtil::NormOpName(cur_while_node_->fullname_with_scope());
  if (graph_type_ == GraphType::kCond) {
    if (op_cache_.find(while_cond_node_) == op_cache_.end()) {
      return;
    }
    graph_name += "_cond_graph";
    graph_out.push_back(*(GetRealOpPtr<Operator>(op_cache_[while_cond_node_])));
  } else {
    graph_name += "_body_graph";
    graph_out = GetWhileBodyOutputs();
  }
  DfGraphPtr df_graph = nullptr;
  if (error_ == 0) {
    if (anf_graph_->ToString() != graph_name) {
      MS_LOG(DEBUG) << "convert anf graph name : " << anf_graph_->ToString() << " to df graph name: " << graph_name;
    }
    df_graph = make_shared<DfGraph>(graph_name);
  } else {
    return;
  }
  MS_LOG(DEBUG) << "set while sub graph input num: " << graph_in.size();
  MS_LOG(DEBUG) << "set while sub graph output num: " << graph_out.size();

  compute_sout_ << "}" << endl;
  df_graph->SetInputs(graph_in).SetOutputs(graph_out);
  compute_graph_ = make_shared<GraphGen<DfGraph>>(df_graph);
  MS_LOG(DEBUG) << "build graph: " << anf_graph_->ToString() << " end";
}

void DfGraphConvertor::BuildWhileAfterSubGraph() {
  // update tuple_out_handle_cache_
  UpdateTupleOutCache();
  size_t i = 0;
  prev_cond_to_while_out_index_.clear();
  for (auto n : prev_while_used_input_index_) {
    if (prev_while_const_input_index_.find(n) == prev_while_const_input_index_.end()) {
      prev_cond_to_while_out_index_[n] = i;
      i++;
    }
  }
  GetCallNodeInputs(cur_while_node_);
  // set up dependencies
  MS_LOG(INFO) << "set up dependencies";
  auto nodes = GetOrderedCNodes(anf_graph_);
  for (auto &it : nodes) {
    SetNodeInput(it);
    SetOpControlInput(it);
    SetSubgraph(it);
    UpdateOpDesc(it);
  }
  MS_LOG(INFO) << "trace output";
  if (graph_outputs_.empty()) {
    TraceOutput(anf_graph_->get_return()->input(1));
  }
  compute_sout_ << "}" << endl;
  return;
}

void DfGraphConvertor::ConvertWhileBody(const AnfNodePtr &node) {
  if (!node->isa<CNode>() || GetCNodeFuncName(node->cast<CNodePtr>()) != prim::kPrimPartial->name()) {
    return;
  }
  MS_LOG(DEBUG) << "begin to convert while node body graph";
  auto graph_node = node->cast<CNodePtr>()->input(1)->cast<ValueNodePtr>();
  MS_EXCEPTION_IF_NULL(graph_node);
  FuncGraphPtr anf_graph = graph_node->value()->cast<FuncGraphPtr>();
  DfGraphConvertor converter(anf_graph);
  converter.use_inputs_ = true;

  const auto &params = anf_graph->parameters();
  converter.inputs_ = params;

  converter.graph_type_ = GraphType::kBody;
  converter.cur_while_node_ = cur_while_node_;
  converter.body_cond_map_ = body_cond_map_;
  converter.while_const_input_index_ = while_const_input_index_;
  converter.while_used_input_index_ = while_used_input_index_;
  converter.const_op_to_value_ = const_op_to_value_;
  converter.ConvertAllNode().BuildWhileSubGraph();
  while_dfgraph_cache_[cur_while_node_]->push_back(converter.compute_graph_);
  std::string name = graph_node->ToString() + "_ge_graph.dot";
  if (MsContext::GetInstance()->get_param<bool>(MS_CTX_SAVE_GRAPHS_FLAG)) {
    converter.DrawComputeGraph(name);
  }
  MS_LOG(DEBUG) << "convert while node body graph end";
  return;
}

void DfGraphConvertor::ConvertWhileCond(const AnfNodePtr &node) {
  MS_LOG(DEBUG) << "begin to convert while node cond graph";
  auto func_graph = node->func_graph();

  DfGraphConvertor converter(func_graph);
  converter.use_inputs_ = true;

  converter.inputs_ = func_graph->parameters();

  converter.graph_type_ = GraphType::kCond;
  converter.cur_while_node_ = cur_while_node_;
  converter.while_cond_node_ = node;
  converter.while_const_input_index_ = while_const_input_index_;
  converter.while_used_input_index_ = while_used_input_index_;
  converter.const_op_to_value_ = const_op_to_value_;
  converter.ConvertAllNode().BuildWhileSubGraph();
  while_dfgraph_cache_[cur_while_node_]->push_back(converter.compute_graph_);
  std::string name = func_graph->ToString() + "_ge_graph.dot";
  if (MsContext::GetInstance()->get_param<bool>(MS_CTX_SAVE_GRAPHS_FLAG)) {
    converter.DrawComputeGraph(name);
  }

  MS_LOG(DEBUG) << "convert while node cond graph end";
}

void DfGraphConvertor::SetWhileOutputHandle(const BaseOpPtr &prev_while_op) {
  if (while_output_handle_cache_.find(prev_while_node_) != while_output_handle_cache_.end()) {
    return;
  }
  auto out_handler = std::make_shared<std::vector<OutHandler>>();
  string str = "output";
  for (size_t i = 0; i < prev_while_node_out_size_; i++) {
    out_handler->emplace_back(prev_while_op, str + std::to_string(i), prev_while_node_);
  }
  while_output_handle_cache_[prev_while_node_] = out_handler;
  return;
}

void DfGraphConvertor::ConvertWhileAfter(const AnfNodePtr &node) {
  if (!node->isa<CNode>() || GetCNodeFuncName(node->cast<CNodePtr>()) != prim::kPrimPartial->name()) {
    return;
  }
  MS_LOG(DEBUG) << "begin to convert while node after graph";
  auto graph_node = node->cast<CNodePtr>()->input(1)->cast<ValueNodePtr>();
  MS_EXCEPTION_IF_NULL(graph_node);
  FuncGraphPtr anf_graph = graph_node->value()->cast<FuncGraphPtr>();
  DfGraphConvertor converter(anf_graph);
  converter.use_inputs_ = true;

  const auto &params = anf_graph->parameters();
  converter.inputs_ = params;

  converter.graph_type_ = GraphType::kAfter;
  converter.prev_after_cond_map_ = after_cond_map_;
  converter.prev_while_node_ = cur_while_node_;
  converter.prev_while_node_out_size_ = cur_while_node_out_size_;
  converter.bypass_node_prev_handle_cache_ = bypass_node_handle_cache_;
  converter.prev_while_used_input_index_ = while_used_input_index_;
  converter.prev_while_const_input_index_ = while_const_input_index_;
  converter.const_op_to_value_ = const_op_to_value_;

  auto while_op = Convert(converter.prev_while_node_);
  converter.SetWhileOutputHandle(while_op);
  converter.ConvertAllNode().BuildWhileAfterSubGraph();
  std::string name = graph_node->ToString() + "_ge_graph.dot";
  if (MsContext::GetInstance()->get_param<bool>(MS_CTX_SAVE_GRAPHS_FLAG)) {
    converter.DrawComputeGraph(name);
  }
  MS_LOG(DEBUG) << "add while after graph " << converter.graph_const_inputs_.size()
                << " const inputs to main graph const inputs";
  std::transform(converter.graph_const_inputs_.begin(), converter.graph_const_inputs_.end(),
                 std::back_inserter(graph_const_inputs_), [](OperatorPtr x) { return x; });

  graph_outputs_ = converter.graph_outputs_;
  MS_LOG(DEBUG) << "convert while node after graph end";
  return;
}

void DfGraphConvertor::ConvertWhileNode(const CNodePtr &node) {
  if (IsSubGraph()) {
    return;
  }

  auto while_graph = while_graph_cache_[node];
  cur_while_node_ = node;

  auto &while_inputs = *(call_input_handle_cache_[node]);
  cur_while_node_out_size_ = while_inputs.size();
  while_dfgraph_cache_[node] = std::make_shared<std::vector<BaseGraphPtr>>();
  // convert cond graph
  MS_LOG(DEBUG) << "convert while cond begin...";
  auto cond_graph_node = while_graph[0];
  ConvertWhileCond(cond_graph_node);
  MS_LOG(DEBUG) << "convert while cond end...";

  // convert body graph
  MS_LOG(DEBUG) << "convert while body begin...";
  auto body_graph_node = while_graph[1];
  ConvertWhileBody(body_graph_node);
  MS_LOG(DEBUG) << "convert while body end...";

  OpAdapterPtr adpt = FindAdapter(node, training_);
  if (adpt == nullptr) {
    MS_LOG(DEBUG) << "Not found adapter";
    return;
  }

  auto op = Convert(node);
  auto graphs = while_dfgraph_cache_[node];
  adpt->SetSubgraph(op, graphs);

  // convert after graph
  MS_LOG(DEBUG) << "convert while after begin...";
  auto after_graph_node = while_graph[kAfterIndexInCache];
  ConvertWhileAfter(after_graph_node);
  MS_LOG(DEBUG) << "convert while after end...";
  return;
}

void DfGraphConvertor::SetSubgraph(const AnfNodePtr &node) {
  if (!node->isa<CNode>()) {
    return;
  }
  MS_LOG(DEBUG) << "set sub graph begin";
  auto cnode = node->cast<CNodePtr>();
  if (IsWhileNode(cnode)) {
    CacheWhileGraph(cnode);
    ConvertWhileNode(cnode);
    MS_LOG(DEBUG) << "set sub graph end....";
    return;
  }

  if (!IsCaseNode(cnode)) {
    MS_LOG(DEBUG) << "set sub graph end....";
    return;
  }
  std::vector<AnfNodePtr> case_inputs;
  std::shared_ptr<std::vector<BaseGraphPtr>> df_branches = std::make_shared<std::vector<BaseGraphPtr>>();
  case_call_input_size_ = 0;
  if (IsNormalGraph()) {
    for (size_t i = 1; i < cnode->inputs().size(); i++) {
      case_inputs.emplace_back(cnode->input(i));
      case_call_input_size_++;
    }
    auto bnode = cnode->input(0)->cast<CNodePtr>()->input(2)->cast<CNodePtr>();

    for (size_t i = 1; i < bnode->inputs().size(); i++) {
      if (!bnode->input(i)->isa<CNode>()) {
        continue;
      }
      auto branch_node = bnode->input(i)->cast<CNodePtr>();
      for (size_t j = kInputOffset; j < branch_node->inputs().size(); j++) {
        if (std::find(case_inputs.begin(), case_inputs.end(), branch_node->input(j)) == case_inputs.end()) {
          case_inputs.emplace_back(branch_node->input(j));
        }
      }
    }
    for (size_t i = 1; i < bnode->inputs().size(); i++) {
      ProcessSubgraph(bnode->input(i), case_inputs);
    }
    for (size_t i = 1; i < bnode->inputs().size(); i++) {
      df_branches->emplace_back(branches_map_[bnode->input(i)]);
    }
  } else {
    std::vector<AnfNodePtr> inputs;
    for (size_t i = 1; i < cnode->inputs().size(); i++) {
      auto node = cnode->input(i);
      if (HasAbstractMonad(node)) {
        continue;
      }
      inputs.push_back(node);
      case_call_input_size_++;
    }
    auto bnode = cnode->input(0)->cast<CNodePtr>()->input(kInputOffset);
    auto cbnode = bnode->cast<CNodePtr>();

    for (size_t i = 1; i < cbnode->inputs().size(); i++) {
      auto br = cbnode->input(i);
      if (!cbnode->input(i)->isa<CNode>()) {
        ProcessSubgraph(br, inputs);
        df_branches->emplace_back(branches_map_[br]);
        continue;
      }

      auto branch_node = cbnode->input(i)->cast<CNodePtr>();
      auto branch_input = inputs;
      for (size_t j = kInputOffset; j < branch_node->inputs().size(); j++) {
        branch_input.push_back(branch_node->input(j));
      }
      ProcessSubgraph(cbnode->input(i), branch_input);
      df_branches->emplace_back(branches_map_[br]);
    }
  }
  if (op_cache_.find(node) == op_cache_.end()) {
    return;
  }

  OpAdapterPtr adpt = FindAdapter(node, training_);
  if (adpt == nullptr) {
    MS_LOG(DEBUG) << "Not found adapter";
    return;
  }

  auto op = Convert(node);

  adpt->SetSubgraph(op, 0, df_branches);
  MS_LOG(DEBUG) << "set sub graph end....";
  return;
}

void DfGraphConvertor::UpdateTupleOutCache() {
  for (auto &it : tuple_out_handle_cache_) {
    std::size_t len = it.second->size();
    for (std::size_t i = 0; i < len; i++) {
      OutHandler handle = (*it.second)[i];
      if (handle.op == nullptr) {
        continue;
      }
      auto handle_op = GetRealOpPtr<Operator>(handle.op);
      string name = handle_op->GetName();
      if (vars_.count(name) && (vars_[name] != nullptr)) {
        (*it.second)[i] = OutHandler(vars_[name], handle.out, handle.node);
        MS_LOG(INFO) << "update tuple_out_handle_cache_ " << name;
      }
    }
  }
}

void DfGraphConvertor::GetCaseNodeInput(const CNodePtr node, const CNodePtr input_node) {
  if (case_input_handle_cache_.find(node) != case_input_handle_cache_.end()) {
    return;
  }
  std::vector<AnfNodePtr> case_inputs;
  const size_t case_index = 1;
  const size_t make_tuple_index = 2;

  AnfNodePtr case_index_iter = input_node->input(case_index);
  AnfNodePtr make_tuple_iter = input_node->input(make_tuple_index);
  AnfNodePtr make_tuple_node = make_tuple_iter;

  std::shared_ptr<std::vector<OutHandler>> tuple_items = std::make_shared<std::vector<OutHandler>>();

  if (IsNormalGraph()) {
    make_tuple_node = make_tuple_iter->cast<CNodePtr>();
    for (size_t i = 1; i < node->inputs().size(); i++) {
      case_inputs.emplace_back(node->input(i));
    }

    auto bnode = input_node->input(2)->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(bnode);
    for (size_t i = 1; i < bnode->inputs().size(); i++) {
      if (!bnode->input(i)->isa<CNode>()) {
        continue;
      }
      auto branch_node = bnode->input(i)->cast<CNodePtr>();
      for (size_t j = 2; j < branch_node->inputs().size(); j++) {
        if (std::find(case_inputs.begin(), case_inputs.end(), branch_node->input(j)) == case_inputs.end()) {
          case_inputs.emplace_back(branch_node->input(j));
        }
      }
    }
    for (size_t i = 0; i < case_inputs.size(); i++) {
      auto item = case_inputs[i];
      tuple_items->push_back(GetHandler(item));
    }
  } else if (IsSubGraph()) {
    auto &inputs = node->inputs();
    for (size_t i = 1; i < inputs.size(); i++) {
      auto input = inputs[i];
      if (HasAbstractUMonad(input) || HasAbstractIOMonad(input)) {
        continue;
      }
      if (input->isa<Parameter>()) {
        auto idx = std::find(inputs_.begin(), inputs_.end(), input) - inputs_.begin();
        tuple_items->push_back(OutHandler(subgraph_input_cache_[idx], "", input));
      } else {
        tuple_items->push_back(GetHandler(input));
      }
    }
    MS_LOG(DEBUG) << "tuple input size of case in sub graph is " << tuple_items->size();
  } else {
    MS_LOG(ERROR) << "case in after graph is not supported.";
    return;
  }

  tuple_out_handle_cache_[make_tuple_node] = tuple_items;

  std::shared_ptr<std::vector<AnfNodePtr>> case_input_items = std::make_shared<std::vector<AnfNodePtr>>();
  (void)case_input_items->emplace_back(case_index_iter);
  (void)case_input_items->emplace_back(make_tuple_iter);
  case_input_handle_cache_[node] = case_input_items;
}

void DfGraphConvertor::GetCallNodeInputs(const CNodePtr &node) {
  if (node == nullptr) {
    return;
  }
  if (call_input_handle_cache_.find(node) != call_input_handle_cache_.end()) {
    return;
  }
  MS_LOG(DEBUG) << "begin to get call node inputs.";

  auto call_input_items = std::make_shared<std::vector<OutHandler>>();
  auto in0 = node->input(0)->cast<CNodePtr>();
  std::vector<AnfNodePtr> inputs(in0->inputs().begin() + kInputOffset, in0->inputs().end());
  std::copy(node->inputs().begin() + 1, node->inputs().end(), std::back_inserter(inputs));

  auto &params = anf_graph_->parameters();
  auto while_op = Convert(node);

  while_const_input_index_.clear();
  std::set<size_t> while_input_node_index;
  for (auto iter = while_used_input_index_.begin(); iter != while_used_input_index_.end(); iter++) {
    auto n = inputs[*iter];
    OutHandler out_handler;
    if (IsAfterGraph() && n->isa<Parameter>()) {
      auto idx = std::find(params.begin(), params.end(), n) - params.begin();
      auto idx_cond = prev_after_cond_map_[idx];
      if (bypass_node_prev_handle_cache_.find(idx_cond) != bypass_node_prev_handle_cache_.end()) {
        out_handler = bypass_node_prev_handle_cache_[idx_cond];
      } else {
        auto idx_out = prev_cond_to_while_out_index_[idx_cond];
        out_handler = while_output_handle_cache_[prev_while_node_]->at(idx_out);
      }
    } else {
      out_handler = GetHandler(inputs[*iter]);
    }
    auto handler_op = GetRealOpPtr<Operator>(out_handler.op);
    if ((handler_op->GetOpType() == "Const" || handler_op->GetOpType() == "Constant") &&
        const_op_to_value_.find(handler_op) != const_op_to_value_.end()) {
      while_const_input_index_[*iter] = out_handler;
    } else {
      while_input_node_index.insert(*iter);
      call_input_items->push_back(out_handler);
    }
  }
  cur_while_node_out_size_ = call_input_items->size();
  bypass_node_handle_cache_.clear();

  for (size_t i = 0; i < inputs.size(); i++) {
    if (while_input_node_index.find(i) == while_input_node_index.end()) {
      auto n = inputs[i];
      if (HasAbstractMonad(n)) {
        continue;
      }
      if (IsAfterGraph() && n->isa<Parameter>()) {
        auto idx = std::find(params.begin(), params.end(), n) - params.begin();
        auto idx_cond = prev_after_cond_map_[idx];
        if (bypass_node_prev_handle_cache_.find(idx_cond) != bypass_node_prev_handle_cache_.end()) {
          bypass_node_handle_cache_[i] = bypass_node_prev_handle_cache_[idx_cond];
        } else {
          auto idx_out = prev_cond_to_while_out_index_[idx_cond];
          bypass_node_handle_cache_[i] = while_output_handle_cache_[prev_while_node_]->at(idx_out);
        }
      } else {
        bypass_node_handle_cache_[i] = GetHandler(n);
      }
    }
  }

  MS_LOG(DEBUG) << "while node out size: " << cur_while_node_out_size_
                << ", while const input size: " << while_const_input_index_.size()
                << ", bypass node size: " << bypass_node_handle_cache_.size();
  auto op = Convert(node);
  auto adpt = FindAdapter(node, training_);
  adpt->SetDynamicOutputNum(op, cur_while_node_out_size_);

  call_input_handle_cache_[node] = call_input_items;
  MS_LOG(DEBUG) << "get call node inputs end.";
  return;
}

void DfGraphConvertor::SetDfGraph() {
  auto df_graph = GetComputeGraph<DfGraph>();
  // set graph input according to the order from anf graph
  std::vector<Operator> inputs;
  if (ConfigManager::GetInstance().dataset_mode() == DS_SINK_MODE) {
    inputs.push_back(*GetRealOpPtr<Operator>(dataset_iter_getnext_));
  } else {
    auto params = anf_graph_->parameters();
    if (use_inputs_) {
      params = inputs_;
      auto anf_params = anf_graph_->parameters();
      for (size_t i = 0; i < params.size(); i++) {
        for (size_t j = 0; j < anf_params.size(); j++) {
          if (TransformUtil::NormOpName(params[i]->ToString()) ==
              TransformUtil::NormOpName(anf_params[j]->ToString())) {
            params[i] = anf_params[j];
          }
        }
      }
    }

    int index = 0;
    for (auto &it : params) {
      auto name = std::static_pointer_cast<Parameter>(it)->name();
      //  the parameters which has not been converted to var
      if (vars_.find(name) == vars_.end()) {
        if (HasAbstractMonad(it)) {
          MS_LOG(INFO) << it->DebugString() << " is a monad parameter, skip.";
          continue;
        }
        auto op = Convert(it);
        MS_EXCEPTION_IF_NULL(op);
        MS_LOG(INFO) << "add not var input " << it->ToString() << ", index " << index;
        if (op == nullptr) {
          MS_LOG(ERROR) << "Convert graph failed!";
          return;
        }
        auto real_op = GetRealOpPtr<Operator>(op);
        MS_EXCEPTION_IF_NULL(real_op);
        UpdateDataOpDesc(it, real_op);

        MS_LOG(INFO) << "add input " << it->ToString() << ", index " << index;
        (void)std::static_pointer_cast<Data>(real_op)->set_attr_index(index++);
        inputs.push_back(*real_op);
      } else if (vars_[name] != nullptr) {
        MS_LOG(INFO) << "add var input " << it->ToString();
        auto op = Convert(it);
        MS_EXCEPTION_IF_NULL(op);
        auto real_op = GetRealOpPtr<Operator>(op);
        MS_EXCEPTION_IF_NULL(real_op);
        auto real_var = GetRealOpPtr<Operator>(vars_[name]);
        MS_EXCEPTION_IF_NULL(real_var);
        UpdateConstOpDesc(it, real_var);
        inputs.push_back(*real_op);
      }
    }
  }

  MS_LOG(DEBUG) << "trace output";
  if (cur_while_node_ == nullptr) {
    graph_outputs_.clear();
    TraceOutput(anf_graph_->get_return()->input(1));
  }

  // Add const nodes as graph input for some operator work with constant
  MS_LOG(INFO) << "graph const input size: " << graph_const_inputs_.size();
  (void)std::transform(graph_const_inputs_.begin(), graph_const_inputs_.end(), std::back_inserter(inputs),
                       [](const OperatorPtr &x) { return *x; });

  MS_LOG(INFO) << "set graph input num: " << inputs.size();
  (void)df_graph->SetInputs(inputs);

  // set graph output
  // set the value of finale return apply node as the output of dataflow graph
  MS_LOG(DEBUG) << "set output";
  MS_LOG(INFO) << "set graph output num: " << graph_outputs_.size();
  std::vector<std::pair<ge::Operator, std::string>> df_graph_outputs;
  std::transform(graph_outputs_.begin(), graph_outputs_.end(), std::back_inserter(df_graph_outputs),
                 [](std::pair<BaseOpPtr, std::string> &iter) {
                   return make_pair(*(GetRealOpPtr<Operator>(iter.first)), iter.second);
                 });
  (void)df_graph->SetOutputs(df_graph_outputs);

  compute_sout_ << "}" << endl;
  // For the graph(e.g. eval_subgraph) whose IterNum is 1, donot set NeedIteration flag.
  if (ConfigManager::GetInstance().iter_num() > 1) {
    df_graph->SetNeedIteration(true);
  }
  return;
}

DfGraphConvertor &DfGraphConvertor::BuildGraph() {
  SetupDatasetIterGetNextNode(dataset_iter_getnext_);
  GraphConvertor::BuildGraph();

  DfGraphPtr df_graph = nullptr;
  if (error_ == SUCCESS) {
    df_graph = make_shared<DfGraph>(anf_graph_->ToString());
    MS_EXCEPTION_IF_NULL(df_graph);
    compute_graph_ = make_shared<GraphGen<DfGraph>>(df_graph);
    SetDfGraph();
  }
  return *this;
}

void DfGraphConvertor::UpdateConstOpDesc(const AnfNodePtr &it, const OperatorPtr &op) const {
  if (!it->isa<Parameter>()) {
    MS_LOG(DEBUG) << "It is not parameter, name: " << it->DebugString();
    return;
  }
  auto para = it->cast<ParameterPtr>();
  MS_EXCEPTION_IF_NULL(para);
  std::string format = kOpFormat_NCHW;
  std::string param_debug_info = para->DebugString();
  auto param_format = param_format_.find(param_debug_info);
  if (param_format != param_format_.end()) {
    format = param_format->second;
    MS_LOG(DEBUG) << "Parameter debug info: " << param_debug_info << ", format is " << format;
  }
  if (format == kOpFormat_NCHW) {
    MS_LOG(DEBUG) << "Format is not changed, no need to update op desc, name: " << param_debug_info;
    return;
  }
  if (!para->has_default()) {
    MS_LOG(DEBUG) << "Parameter has no default, no need to update op desc, name: " << param_debug_info;
    return;
  }
  auto value = para->default_param();
  MS_EXCEPTION_IF_NULL(value);
  auto tensor = value->cast<std::shared_ptr<tensor::Tensor>>();
  MS_EXCEPTION_IF_NULL(tensor);
  auto const_op_desc = TransformUtil::GetGeTensorDesc(tensor->shape_c(), tensor->data_type(), format);
  if (const_op_desc == nullptr) {
    MS_LOG(WARNING) << "Create parameter " << para->name() << " output descriptor failed!";
    return;
  }
  (void)std::static_pointer_cast<Constant>(op)->update_output_desc_y(*const_op_desc);
}

void DfGraphConvertor::UpdateDataOpDesc(const AnfNodePtr &it, const OperatorPtr &op) const {
  auto node = std::static_pointer_cast<AnfNode>(it);
  if (node == nullptr) {
    MS_LOG(ERROR) << "Update data op descriptor failed! Invalid node.";
    return;
  }
  std::vector<int64_t> shape;
  if (auto normal_shape_ptr = dyn_cast<abstract::Shape>(node->Shape()); normal_shape_ptr != nullptr) {
    shape = normal_shape_ptr->shape();
  } else if (auto no_shape_ptr = dyn_cast<abstract::NoShape>(node->Shape()); no_shape_ptr != nullptr) {
    shape = {};
  } else {
    MS_LOG(INFO) << "Invalid shape to update data op descriptor.";
    return;
  }
  if (node->Type() == nullptr) {
    MS_LOG(INFO) << "Invalid type to update data op descriptor.";
    return;
  }
  TypeId me_type = node->Type()->type_id();
  if (kObjectTypeTensorType == me_type) {
    me_type = dyn_cast<TensorType>(node->Type())->element()->type_id();
  }
  std::ostringstream buf;
  buf << "[" << shape << "]";
  MS_LOG(INFO) << "input shape is " << buf.str() << ", type is " << me_type;
  std::string format = "NCHW";
  if (it->isa<Parameter>()) {
    auto param = it->cast<ParameterPtr>();
    std::string param_name = param->DebugString();
    auto param_format = param_format_.find(param_name);
    if (param_format != param_format_.end()) {
      format = param_format->second;
      MS_LOG(DEBUG) << "parameter: " << param_name << ", format is " << format;
    }
  }
  auto desc = TransformUtil::GetGeTensorDesc(shape, me_type, format);
  if (desc == nullptr) {
    MS_LOG(ERROR) << "Update data op descriptor failed! TensorDesc is null.";
  } else {
    (void)std::static_pointer_cast<Data>(op)->update_input_desc_x(*desc);
    (void)std::static_pointer_cast<Data>(op)->update_output_desc_y(*desc);
  }
}

void DfGraphConvertor::AutoMonadSetInput(const AnfNodePtr &node) {
  if (monad_control_edge_cache_.find(node) == monad_control_edge_cache_.end()) {
    return;
  }

  auto src_ops = ToOperatorPtr(node);
  if (src_ops != nullptr) {
    for (auto &dest : monad_control_edge_cache_[node]) {
      auto dest_ops = ToOperatorPtr(dest);
      if (dest_ops == nullptr) {
        continue;
      }
      auto real_dest_ops = GetRealOpPtr<Operator>(dest_ops);
      auto real_src_ops = GetRealOpPtr<Operator>(src_ops);
      MS_EXCEPTION_IF_NULL(real_dest_ops);
      MS_EXCEPTION_IF_NULL(real_src_ops);
      (void)real_dest_ops->AddControlInput(*real_src_ops);
#ifdef DRAW_GE_GRAPH
      compute_sout_ << op_draw_name_[node] << " -> " << op_draw_name_[dest] << "[style=\"dotted\"]" << endl;
#endif
    }
  }
}

void DfGraphConvertor::SetOpControlInput(const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  AutoMonadSetControlInput(node);
  if (control_edge_cache_.find(node) == control_edge_cache_.end()) {
    return;
  }

  std::vector<ControlEdge> control_edges = control_edge_cache_[node];
  if ((control_edges.empty())) {
    MS_LOG(ERROR) << "Get control edge node's src or dest operator failed";
    return;
  }

  for (auto &item : control_edges) {
    auto dest_op = GetRealOpPtr<Operator>(item.dest_op);
    auto src_op = GetRealOpPtr<Operator>(item.src_op);
    (void)dest_op->AddControlInput(*src_op);
  }
}

void DfGraphConvertor::ConvertReshape(const CNodePtr node) {
  MS_LOG(INFO) << "Convert the second input of reshape to op attr.";
  const auto kInputNum = 3;
  if (node->size() < kInputNum) {
    MS_LOG(WARNING) << "Reshape must have two inputs.";
    return;
  }
  OpAdapterPtr adpt = FindAdapter(node, training_);
  if (adpt == nullptr) {
    return;
  }
  auto op = adpt->Generate(node);
  MS_EXCEPTION_IF_NULL(op);
  // get shape form attr
  auto value_node = node->input(0)->cast<ValueNodePtr>();
  MS_EXCEPTION_IF_NULL(value_node);
  MS_EXCEPTION_IF_NULL(value_node->value());
  auto primitive = value_node->value()->cast<PrimitivePtr>();
  MS_EXCEPTION_IF_NULL(primitive);
  auto value = primitive->GetAttr("shape");
  std::vector<int64_t> list;
  list = CastToInt(value);
  auto real_op = GetRealOpPtr<Operator>(op);
  (void)real_op->SetAttr("shape", list);
  op_cache_[node] = op;
}

void DfGraphConvertor::ConvertConv2D(const CNodePtr node) {
  MS_EXCEPTION_IF_NULL(node);
  OpAdapterPtr adpt = FindAdapter(node, training_);
  if (adpt == nullptr) {
    return;
  }
  auto op = adpt->Generate(node);
  MS_EXCEPTION_IF_NULL(op);
  auto value_node = node->input(0)->cast<ValueNodePtr>();
  MS_EXCEPTION_IF_NULL(value_node);
  MS_EXCEPTION_IF_NULL(value_node->value());
  auto primitive = value_node->value()->cast<PrimitivePtr>();
  MS_EXCEPTION_IF_NULL(primitive);
  auto value = primitive->GetAttr("padding");
  if (value != nullptr) {
    std::string pad_mode = GetValue<std::string>(value);
    auto real_op = GetRealOpPtr<Operator>(op);
    (void)real_op->SetAttr("padding", pad_mode);
  }
  op_cache_[node] = op;
}

OutHandler DfGraphConvertor::GetHandler(const AnfNodePtr &node) {
  if (node == nullptr) {
    MS_LOG(ERROR) << "Get nullptr while getting handler from node";
    return OutHandler(nullptr, "");
  }
  auto op = Convert(node);
  if (op != nullptr) {
    auto real_op = GetRealOpPtr<Operator>(op);
    auto name = real_op->GetName();
    if (vars_.count(name) && vars_[name] != nullptr) {
      op = vars_[name];
      MS_LOG(DEBUG) << "update tuple_out_handle_cache_ " << name;
    }
    return OutHandler(op, "", node);
  } else if (out_handle_cache_.find(node) != out_handle_cache_.end()) {
    return out_handle_cache_[node];
  } else {
    MS_LOG(DEBUG) << "Add an empty out handler: " << node->ToString();
    return OutHandler();
  }
}

const std::vector<std::string> trans_var_list = {string(kNameAssign), string(kNameAssignAdd), string(kNameAssignSub)};

AnfNodePtr DfGraphConvertor::TransformConstOp(const CNodePtr &node, AnfNodePtr pred) {
  // transform "Const" op to "Variable" op when the next node is "Assign" op.
  std::string c_name = GetCNodeTargetFuncName(node);
  auto pos = std::find(trans_var_list.begin(), trans_var_list.end(), c_name);
  if (!training_ && !IsSubGraph() && pos != trans_var_list.end() && pred->isa<Parameter>()) {
    std::string name = std::static_pointer_cast<Parameter>(pred)->name();
    auto op_itor = op_cache_.find(pred);
    if (op_itor == op_cache_.end()) {
      MS_LOG(EXCEPTION) << "Can not find op for node " << pred->ToString() << ".";
      return nullptr;
    }
    auto it_op = GetRealOpPtr<Operator>(op_itor->second);
    MS_EXCEPTION_IF_NULL(it_op);
    if (it_op != nullptr && (it_op->GetOpType() == "Constant" || it_op->GetOpType() == "Const") &&
        vars_.find(name) != vars_.end()) {
      auto variable = std::make_shared<Variable>(name);
      auto desc = GetRealOpPtr<Operator>(vars_[name])->GetOutputDesc("y");
      (void)variable->update_output_desc_y(desc);
      MS_LOG(DEBUG) << "Trans to variable, var = " << variable->GetName() << ".";
      auto base_var = make_shared<OpGen<Operator>>(variable);
      op_itor->second = base_var;  // replace parameter with variable
      vars_[name] = base_var;
    }
  }
  return pred;
}

void DfGraphConvertor::AddGraphConstInput(const BaseOpPtr &op) {
  if (IsSubGraph()) {
    return;
  }
  auto real_op = GetRealOpPtr<Operator>(op);
  MS_EXCEPTION_IF_NULL(real_op);
  if (real_op->GetOpType() == "Constant" || real_op->GetOpType() == "Const") {
    graph_const_inputs_.push_back(real_op);
  }
}

void DfGraphConvertor::ProcessSubgraph(const AnfNodePtr &node, const std::vector<AnfNodePtr> &inputs) {
  ValueNodePtr graph_node = nullptr;
  if (node->isa<CNode>()) {
    graph_node = node->cast<CNodePtr>()->input(1)->cast<ValueNodePtr>();
  } else if (node->isa<ValueNode>()) {
    graph_node = node->cast<ValueNodePtr>();
  } else {
    return;
  }

  MS_EXCEPTION_IF_NULL(graph_node);
  FuncGraphPtr anf_graph = graph_node->value()->cast<FuncGraphPtr>();
  DfGraphConvertor converter(anf_graph);
  converter.use_inputs_ = true;
  converter.inputs_ = inputs;
  if (IsSubGraph()) {
    converter.case_call_input_size_ = case_call_input_size_;
    auto &params = anf_graph->parameters();
    for (size_t i = case_call_input_size_; i < inputs.size(); i++) {
      auto p = inputs[i];
      if (HasAbstractMonad(p)) {
        continue;
      }
      if (p->isa<Parameter>()) {
        auto idx = std::find(inputs_.begin(), inputs_.end(), p) - inputs_.begin();
        auto idx_cond = body_cond_map_[idx];
        if (while_const_input_index_.find(idx_cond) != while_const_input_index_.end()) {
          auto temp = while_const_input_index_[idx_cond].op;
          auto real_temp = GetRealOpPtr<Operator>(temp);
          MS_EXCEPTION_IF_NULL(real_temp);
          auto name = real_temp->GetName();
          auto value = const_op_to_value_[real_temp];
          MS_EXCEPTION_IF_NULL(value);
          auto adpt_const = FindAdapter(kNameConst, training_);
          if (adpt_const == nullptr) continue;
          name += "_case";
          auto const_op = adpt_const->Generate(name);
          (void)adpt_const->SetAttr(const_op, "value", value);
          auto const_op_desc = TransformUtil::GetGeTensorDesc(value->shape_c(), value->data_type(), kOpFormat_NCHW);
          if (const_op_desc == nullptr) {
            MS_LOG(WARNING) << "Create variable " << name << " output descriptor failed!";
            continue;
          }
          auto real_const = GetRealOpPtr<Operator>(const_op);
          MS_EXCEPTION_IF_NULL(real_const);
          (void)std::static_pointer_cast<Constant>(real_const)->update_output_desc_y(*const_op_desc);
          auto n = params.at(i - case_call_input_size_);
          converter.op_cache_[n] = const_op;
          MS_LOG(DEBUG) << "node :" << n->ToString() << " and op: " << real_const->GetName()
                        << " has cached in graph: " << anf_graph->ToString();
        }
      }
    }
  }

  (void)converter.ConvertAllNode().BuildGraph();
#ifdef ENABLE_DUMP_IR
  std::string name = graph_node->ToString() + "_ge_graph.dot";
  if (MsContext::GetInstance()->get_param<bool>(MS_CTX_SAVE_GRAPHS_FLAG)) {
    converter.DrawComputeGraph(name);
  }
#endif
  branches_map_[node] = converter.compute_graph_;
  return;
}

// Update GE op's shape and type info
void DfGraphConvertor::UpdateOpDesc(const AnfNodePtr node) {
  if (node == nullptr || !node->isa<CNode>()) {
    return;
  }

  if (op_cache_.find(node) == op_cache_.end()) {
    return;
  }

  OpAdapterPtr adpt = FindAdapter(node, training_);
  if (adpt == nullptr) {
    error_ = NOT_FOUND;
    return;
  }

  // get Operator from op_cache_
  auto op = Convert(node);
  adpt->UpdateOutputDesc(op, node->Shape(), node->Type(), node);
  auto real_op = GetRealOpPtr<Operator>(op);
  MS_EXCEPTION_IF_NULL(real_op);
  std::string name = real_op->GetOpType();
  if (name == prim::kPrimNonZeroWithValueShape->name()) {
    auto op_desc = ge::OpDescUtils::GetOpDescFromOperator(*real_op);
    if (op_desc == nullptr) {
      return;
    }
    const auto output_desc0 = op_desc->MutableOutputDesc("out_value");
    ge::TensorUtils::SetReuseInput(*output_desc0, true);
    ge::TensorUtils::SetReuseInputIndex(*output_desc0, 0);

    const auto output_desc1 = op_desc->MutableOutputDesc("out_index");
    ge::TensorUtils::SetReuseInput(*output_desc1, true);
    ge::TensorUtils::SetReuseInputIndex(*output_desc1, 1);
  }
}

Status DfGraphConvertor::TryConvertValueNodeToMultiConst(const ValueNodePtr node) {
  MS_EXCEPTION_IF_NULL(node);
  ValuePtr value = node->value();
  MS_EXCEPTION_IF_NULL(value);
  if (!value->isa<ValueList>() && !value->isa<ValueTuple>()) {
    return FAILED;
  }

  auto vec = value->isa<ValueTuple>() ? value->cast<ValueTuplePtr>()->value() : value->cast<ValueListPtr>()->value();
  if (vec.empty()) {
    return FAILED;
  }

  std::shared_ptr<std::vector<OutHandler>> tuple_items = std::make_shared<std::vector<OutHandler>>();
  for (size_t i = 0; i < vec.size(); i++) {
    MS_EXCEPTION_IF_NULL(vec[i]);
    if (vec[i]->isa<MeTensor>()) {
      GeTensorPtr ge_tensor = TransformUtil::ConvertTensor(vec[i]->cast<MeTensorPtr>(), kOpFormat_NCHW);
      auto const_op = std::make_shared<Constant>(node->fullname_with_scope() + "/const/inputs/" + std::to_string(i));
      auto base_op = make_shared<OpGen<Operator>>(const_op);
      AddGraphConstInput(base_op);
      (void)const_op->set_attr_value(*ge_tensor);
      (void)const_op->update_output_desc_y(ge_tensor->GetTensorDesc());
      (void)tuple_items->emplace_back(OutHandler(base_op, ""));
    } else {
      return FAILED;
    }
  }
  if (tuple_items->empty()) {
    return FAILED;
  }

  tuple_out_handle_cache_[node] = tuple_items;
  return SUCCESS;
}

BaseOpPtr DfGraphConvertor::ConvertValueNode(const ValueNodePtr node) {
  auto op = GraphConvertor::ConvertValueNode(node);
  auto real_op = GetRealOpPtr<Operator>(op);
  auto const_op = std::static_pointer_cast<Constant>(real_op);
  if (const_op == nullptr) {
    MS_LOG(ERROR) << "Get Constant operator failed";
    return nullptr;
  }
  auto ge_tensor = const_op->get_attr_value();
  auto ge_desc = ge_tensor.GetTensorDesc();
  (void)const_op->update_output_desc_y(ge_desc);

  op_cache_[node] = op;
  return op_cache_[node];
}
}  // namespace transform
}  // namespace mindspore
