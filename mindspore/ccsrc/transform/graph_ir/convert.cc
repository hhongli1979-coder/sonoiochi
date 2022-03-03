/**
 * Copyright 2019-2021 Huawei Technologies Co., Ltd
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

#include "include/transform/graph_ir/convert.h"

#include <cinttypes>
#include <algorithm>
#include <queue>
#include <stack>
#include "include/common/utils/utils.h"

#include "frontend/operator/ops.h"
#include "utils/anf_utils.h"
#include "utils/log_adapter.h"
#include "ir/graph_utils.h"
#include "utils/symbolic.h"
#include "include/common/utils/config_manager.h"
#include "include/common/utils/convert_utils.h"
#include "utils/ms_context.h"
#include "utils/check_convert_utils.h"
#include "include/transform/graph_ir/op_adapter_map.h"
#include "ops/state_ops.h"
#include "ops/array_ops.h"
#include "ops/elewise_calculation_ops.h"
#include "ops/math_ops.h"
#ifdef ENABLE_D
#include "ops/save_ops.h"
#endif
#include "transform/graph_ir/op_adapter.h"
#include "transform/graph_ir/op_adapter_desc.h"

namespace mindspore {
namespace transform {
using ge::Operator;
using mindspore::kAnyValue;
using std::make_shared;
using std::shared_ptr;
using std::string;
using std::vector;
using Variable = ge::op::Variable;
using Constant = ge::op::Constant;
using Assign = ge::op::Assign;
using Data = ge::op::Data;
using std::endl;

constexpr size_t INPUT_OFFSET = 2;
constexpr size_t SWITCH_INPUT_SIZE = 4;
constexpr size_t SWITCH_BODY_INDEX = 2;
constexpr size_t SWITCH_AFTER_INDEX = 3;

namespace {
std::vector<AnfNodePtr> GetOrderedCNodes(const FuncGraphPtr fg, const AnfNodePtr node = nullptr) {
  MS_EXCEPTION_IF_NULL(fg);
  auto BelongSameGraph = std::bind(IncludeBelongGraph, fg, std::placeholders::_1);
  auto succ_include_fv = [&fg](const AnfNodePtr &node) -> std::vector<AnfNodePtr> {
    std::vector<AnfNodePtr> vecs;
    if (node == nullptr) {
      return vecs;
    }
    if (node->isa<CNode>()) {
      auto cnode = node->cast<CNodePtr>();
      auto &inputs = cnode->inputs();
      // Check if free variables used.
      for (const auto &input : inputs) {
        auto input_fg = GetValueNode<FuncGraphPtr>(input);
        if (input_fg) {
          for (auto &fv : input_fg->free_variables_nodes()) {
            if (fv->func_graph() == fg && fg->nodes().contains(fv)) {
              vecs.push_back(fv);
            }
          }
        }
      }
      (void)vecs.insert(vecs.end(), inputs.begin(), inputs.end());
    }
    return vecs;
  };

  return (node == nullptr) ? TopoSort(fg->get_return(), succ_include_fv, BelongSameGraph)
                           : TopoSort(node, succ_include_fv, BelongSameGraph);
}
}  // namespace

// ---------------implement of DfGraphConvertor-------------
bool IsCaseNode(const CNodePtr node) {
  MS_EXCEPTION_IF_NULL(node);
  if (!node->inputs().empty() && node->input(0)->isa<CNode>() &&
      GetCNodeFuncName(node->input(0)->cast<CNodePtr>()) == "switch_layer") {
    return true;
  }
  return false;
}

bool IsPartialCNode(const AnfNodePtr node) {
  MS_EXCEPTION_IF_NULL(node);
  if (!node->isa<CNode>()) {
    return false;
  }
  auto cnode = node->cast<CNodePtr>();
  if (GetCNodeFuncName(cnode) == prim::kPrimPartial->name()) {
    return true;
  }
  return false;
}

bool IsPartialSuccNode(const AnfNodePtr node) {
  MS_EXCEPTION_IF_NULL(node);
  if (!node->isa<CNode>()) {
    return false;
  }
  auto cnode = node->cast<CNodePtr>();
  if (!cnode->inputs().empty()) {
    for (size_t i = 0; i < cnode->inputs().size(); i++) {
      if (IsPartialCNode(cnode->input(i))) {
        return true;
      }
    }
  }
  return false;
}

bool IsWhileNode(const AnfNodePtr node) {
  if (!node->isa<CNode>()) {
    return false;
  }
  if (!IsPartialSuccNode(node)) {
    return false;
  }
  auto cnode = node->cast<CNodePtr>();
  if (!IsPartialCNode(cnode->input(0))) {
    return false;
  }
  auto partial_node = cnode->input(0);

  auto c_partial_node = partial_node->cast<CNodePtr>();

  auto graph_node = c_partial_node->input(1)->cast<ValueNodePtr>();
  MS_EXCEPTION_IF_NULL(graph_node);
  FuncGraphPtr cond_graph = graph_node->value()->cast<FuncGraphPtr>();
  const auto &cond_set = cond_graph->nodes();
  for (auto beg = cond_set.begin(); beg != cond_set.end(); beg++) {
    if (!((*beg)->isa<CNode>())) {
      continue;
    }
    auto c_beg = (*beg)->cast<CNodePtr>();
    if (IsPartialSuccNode(c_beg) && c_beg->inputs().size() == SWITCH_INPUT_SIZE &&
        IsPartialCNode(c_beg->input(SWITCH_BODY_INDEX)) && IsPartialCNode(c_beg->input(SWITCH_AFTER_INDEX)) &&
        GetCNodeFuncName(c_beg) == prim::kPrimSwitch->name()) {
      auto func_graph = node->func_graph();
      MS_LOG(INFO) << "there is while node: " << node->ToString() << " in graph: " << func_graph->ToString();
      return true;
    }
  }
  return false;
}

std::string GetCNodeTargetFuncName(const CNodePtr cnode) {
  if (IsCaseNode(cnode)) {
    return string(kNameCase);
  }
  if (IsWhileNode(cnode)) {
    return string(kNameWhile);
  }
  auto name = GetCNodeFuncName(cnode);
  if (name == "switch_layer") {
    name = "";
  }
  return name;
}

bool IsDynamicShapeNode(const AnfNodePtr node) {
  auto shape = node->Shape();
  if (shape == nullptr) {
    return false;
  }
  if (!shape->isa<abstract::Shape>()) {  // do not accept tuple shape as call node input
    return false;
  }
  if (AnfUtils::IsShapeDynamic(shape->cast<abstract::ShapePtr>())) {
    return true;
  }
  return false;
}

OpAdapterPtr DfGraphConvertor::FindAdapter(const AnfNodePtr node, bool train) {
  MS_EXCEPTION_IF_NULL(node);
  if (node->isa<CNode>()) {
    auto cnode = node->cast<CNodePtr>();

    std::string name = kNameCustomOp;
    if (!IsCustomCNode(cnode)) {
      name = GetCNodeTargetFuncName(cnode);
    }

    auto it_adpt = OpAdapterMap::get().find(name);
    if (it_adpt != OpAdapterMap::get().end()) {
      return it_adpt->second->Get(train);
    }
    MS_LOG(EXCEPTION) << "Can't find OpAdapter for " << name;
  }

  if (node->isa<ValueNode>()) {
    return OpAdapterMap::get()[kNameConst]->Get(train);
  }
  if (node->isa<Parameter>()) {
    return OpAdapterMap::get()[kNameParam]->Get(train);
  }
  return OpAdapterPtr(nullptr);
}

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
    vars_["npu_runconfig/iterations_per_loop"] = var_iter_num;
    vars_["npu_runconfig/loop_cond"] = var_loop_cond;
    vars_["npu_runconfig/one"] = var_one;
    vars_["npu_runconfig/zero"] = var_zero;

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

OpAdapterPtr DfGraphConvertor::FindAdapter(const std::string &name, bool train) {
  auto it = OpAdapterMap::get().find(name);
  if (it != OpAdapterMap::get().end()) {
    return it->second->Get(train);
  }
  MS_LOG(EXCEPTION) << "Can't find OpAdapter for " << name;
}

void DfGraphConvertor::DrawParamInitSubGraph(const std::string &name, const AnfNodePtr &it) {
  // draw init subgraph
  init_sout_ << "op_assign" << it.get() << "[label=<";
  init_sout_ << "<table border='1' cellborder='1'>" << endl;
  init_sout_ << "<tr>";
  init_sout_ << "<td port='1'>resource</td>";
  init_sout_ << "<td port='2'>value</td>";
  init_sout_ << "</tr>" << endl;
  init_sout_ << "<tr><td colspan=\"2\">"
             << "\"assign_" << name << "\"</td></tr>" << endl;
  init_sout_ << "</table>> shape=plaintext]" << endl;
  init_sout_ << "param" << it.get() << "[shape=octagon, label=\"" << name << "\"]" << endl;
  init_sout_ << "const" << it.get() << "[label= \"" << name << "_const"
             << "\" shape=ellipse]" << endl;
  init_sout_ << "param" << it.get() << "->"
             << "op_assign" << it.get() << ":1" << endl;
  init_sout_ << "const" << it.get() << "->"
             << "op_assign" << it.get() << ":2" << endl;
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
          op_cache_[it.get()] = iter->second;
          // #ifdef DRAW_GE_GRAPH
          compute_sout_ << op_draw_name_[params_[name].get()] << " -> " << op_draw_name_[it.get()]
                        << "[style=\"dotted\"]" << endl;
          // #endif
        }
      } else if (IsValueNode<RefKey>(it)) {
        auto refkey = GetValueNode<RefKeyPtr>(it);
        MS_EXCEPTION_IF_NULL(refkey);
        auto name = refkey->tag();
        auto iter = vars_.find(name);  // get corresponding variable op
        if (iter != vars_.end()) {
          op_cache_[it.get()] = iter->second;
          compute_sout_ << op_draw_name_[params_[name].get()] << " -> " << op_draw_name_[it.get()]
                        << "[style=\"dotted\"]" << endl;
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
    this->init_graph_ = init_graph;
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
      out_handle_cache_[it.get()] = OutHandler(dataset_iter_getnext_, "y" + std::to_string(getnext_idx));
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
  this->broadcast_graph_ = broadcast_graph;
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
    auto op_itor = op_cache_.find(node.get());
    if (op_itor == op_cache_.end()) {
      MS_LOG(EXCEPTION) << "Can not find op for node " << node->ToString() << ".";
    }
    auto adpt = FindAdapter(kNameParam, training_);
    if (adpt == nullptr) continue;
    auto param_op = adpt->generate(name + "_data");
    MS_LOG(INFO) << "Add parameter " << name << " as input, index " << index << ".";

    if (!training_) {
      auto adpt_const = FindAdapter(kNameConst, training_);
      if (adpt_const == nullptr) continue;
      auto const_op = adpt_const->generate(name + "_const");
      (void)adpt_const->setAttr(const_op, "value", it.second);

      auto const_op_desc = TransformUtil::GetGeTensorDesc(it.second->shape_c(), it.second->data_type(), kOpFormat_NCHW);
      if (const_op_desc == nullptr) {
        MS_LOG(WARNING) << "Create variable " << name << " output descriptor failed!";
        continue;
      }
      (void)std::static_pointer_cast<Constant>(const_op)->update_output_desc_y(*const_op_desc);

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
      (void)std::static_pointer_cast<Data>(param_op)->set_attr_index(index++);
      auto init_var = std::make_shared<Variable>(name);
      auto assign_op = std::make_shared<Assign>("assign_" + name);
      (void)init_var->update_output_desc_y(*desc);
      (void)assign_op->set_input_ref(*init_var).set_input_value(*param_op);
      init_input.push_back(*init_var);
      init_ops_.push_back(param_op);
      init_ops_.push_back(assign_op);
      init_ops_.push_back(init_var);
    }

    auto variable = std::make_shared<Variable>(name);
    (void)variable->update_output_desc_y(*desc);
    // do not use read variable while variable sink
    MS_LOG(DEBUG) << "InitParam, op_name = " << name << ", var = " << variable->GetName() << ".";
    op_itor->second = variable;  // replace parameter with variable
    vars_[name] = variable;      // prevent the variable operator from being freed
    DrawParamInitSubGraph(name, node);
  }
  InitLoopVar(&init_input);
  SetupParamInitSubGraph(tensors, &init_input);
}

// convert all parameter need initialize to variable
DfGraphConvertor &DfGraphConvertor::InitParam(const TensorOrderMap &tensors) {
  size_t input_idx = 0;
  if (error_ != 0) {
    return *this;
  }
  if (anf_graph_ == nullptr || anf_graph_->output() == nullptr) {
    error_ = INVALID_ARGUMENT;
    MS_LOG(ERROR) << "Invalid AnfGraph in InitParam.";
    return *this;
  }

  // Processing input with MakeDatasetHandler
  for (auto &it : anf_graph_->parameters()) {
    auto op_itor = op_cache_.find(it.get());  // converted node
    if (it->isa<Parameter>() && op_itor != op_cache_.end()) {
      string name = std::static_pointer_cast<Parameter>(it)->name();
      auto tensor_itor = tensors.find(name);  // in init value map
      if (tensor_itor == tensors.end()) {
        DfGraphConvertor::MakeDatasetHandler(name, input_idx, it);
        input_idx++;
      }
    }
  }
  InitParamWithData(tensors);
  init_sout_ << "}" << endl;
  return *this;
}

#if (defined ENABLE_D)
void DfGraphConvertor::BuildSaveCheckpointGraph() {
  std::vector<Operator> graph_inputs;
  ge::op::Save save_op("save_parms");
  int save_op_is_active = 0;
  size_t index = 0;
  string name;

  int32_t count_size = std::count_if(vars_.begin(), vars_.end(), [](const auto &it) {
    return (it.second == nullptr || it.first.find("/") != std::string::npos);
  });

  (void)save_op.create_dynamic_input_tensors(vars_.size() - static_cast<size_t>(count_size));

  // for each "parameter" in anf graph excluding "input"
  for (const auto &it : vars_) {
    name = it.first;
    if (it.second == nullptr || name.find("/") != std::string::npos) continue;
    Variable variable(name);
    (void)variable.update_output_desc_y(it.second->GetOutputDesc(0));
    (void)save_op.set_dynamic_input_tensors(index++, variable);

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

    checkpoint_sout_ << "param" << it.second << "[shape=octagon, label=\"" << name << "\"]" << endl;

    checkpoint_sout_ << "param" << it.second << "->"
                     << "op_save" << &save_op << ":1" << endl;
    save_op_is_active = 1;
  }
  if (save_op_is_active) {
    std::vector<Operator> graph_output;
    graph_output.emplace_back(save_op);
    DfGraphPtr checkpoint_graph = std::make_shared<DfGraph>("checkpoint");
    (void)checkpoint_graph->SetInputs(graph_inputs);
    (void)checkpoint_graph->SetOutputs(graph_output);
    this->save_ckp_graph_ = checkpoint_graph;
  } else {
    this->save_ckp_graph_ = nullptr;
  }

  checkpoint_sout_ << "}" << endl;
  return;
}
#endif

DfGraphConvertor &DfGraphConvertor::GenerateBroadcastGraph(const TensorOrderMap &tensors) {
  if (error_ != 0) {
    return *this;
  }
  if (anf_graph_ == nullptr || anf_graph_->output() == nullptr) {
    error_ = INVALID_ARGUMENT;
    MS_LOG(ERROR) << "Invalid AnfGraph in generate broadcast graph";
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
    auto op_itor = op_cache_.find(it.get());  // converted node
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
    DfGraphConvertor::SetupBroadcast(broadcast, broadcast_desc, broadcast_graph, broadcast_input);
  } else {
    this->broadcast_graph_ = nullptr;
  }
  return *this;
}

DfGraphConvertor &DfGraphConvertor::GenerateCheckpointGraph() {
  if (error_ != 0) {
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
  if (error_ != 0) {
    return *this;
  }
  if (anf_graph_ == nullptr || anf_graph_->output() == nullptr) {
    MS_LOG(ERROR) << "Invalid AnfGraph";
    error_ = FAILED;
    return *this;
  }

  compute_sout_.clear();
  compute_sout_ << "digraph {" << endl;
  init_sout_.clear();
  init_sout_ << "digraph {" << endl;
#ifdef ENABLE_D
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  if (ms_context->backend_policy() == "ge") {
    checkpoint_sout_.clear();
    checkpoint_sout_ << "digraph {" << endl;
  }
#endif
  restore_checkpoint_sout_.clear();
  restore_checkpoint_sout_ << "digraph {" << endl;

  // Convert all anf node to Operator
  MS_LOG(DEBUG) << "convert all node";
  std::vector<AnfNodePtr> nodes = GetOrderedCNodes(anf_graph_, while_cond_node_);
  for (auto &it : nodes) {
    if (IsSubGraph() && it->isa<Parameter>()) {
      continue;
    }
    if (IsSubGraph() && (IsPartialSuccNode(it) || IsPartialCNode(it))) {
      continue;
    }
    (void)Convert(it);
    if (this->error_ != 0) {
      MS_LOG(ERROR) << "failed to convert node: " << it->DebugString() << ".";
    }
  }

  // Create dataset iterator and iterator_getnext node
  if (ConfigManager::GetInstance().dataset_mode() == DS_SINK_MODE) {
    DatasetGraphParam param = ConfigManager::GetInstance().dataset_param();
    MS_LOG(INFO) << "Dataset param is " << param.ToString() << ".";
    // GetNext
    auto iter_getnext_op = make_shared<ge::op::GetNext>("get_next_tmp");
    std::vector<enum ge::DataType> getnext_types;
    const auto &origin_ge_types = param.ge_types();
    std::transform(
      origin_ge_types.begin(), origin_ge_types.end(), std::back_inserter(getnext_types),
      [](int64_t t_num) -> enum ge::DataType { return static_cast<enum ge::DataType>(t_num); });
    (void)iter_getnext_op->set_attr_output_types(getnext_types);
    (void)iter_getnext_op->set_attr_output_shapes(param.shapes());
    (void)iter_getnext_op->set_attr_channel_name(param.queue_name());

    // save iter_getnext_op for later use
    dataset_iter_getnext_ = iter_getnext_op;
  }

  // return the data flow graph
  return *this;
}

void DfGraphConvertor::TraceOutputFromTupleGetItem(const AnfNodePtr &anf_out) {
  auto it = out_handle_cache_.find(anf_out.get());
  if (it != out_handle_cache_.end()) {
    OutHandler handle = it->second;
    auto op = handle.op;
    if (op != nullptr) {
      MS_LOG(INFO) << "op name: " << op->GetName() << ", op type: " << op->GetOpType() << ", out_name: " << handle.out;
      (void)graph_outputs_.emplace_back(*op, handle.out);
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
      (void)graph_outputs_.emplace_back(*op, "");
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
        auto item = out_handle_cache_.find(pre_node.get());
        if (item != out_handle_cache_.end()) {
          index = item->second.out;
        } else {
          MS_LOG(WARNING) << "Can't get operator: " << anf_out->fullname_with_scope() << " 's output item";
        }
      }
      MS_LOG(INFO) << "Add graph output: " << anf_out->fullname_with_scope() << ":" << index;
      (void)graph_outputs_.emplace_back(*op, index);
    }
  }
}

void DfGraphConvertor::TraceOutputFromParameter(const AnfNodePtr &anf_out) {
  if (!anf_out->isa<Parameter>()) {
    return;
  }

  if (IsAfterGraph()) {
    auto iter = std::find(inputs_.begin(), inputs_.end(), anf_out);
    auto node_without_monad = GetGraphParamsWithoutMonad(anf_graph_->parameters());
    auto it_dy = std::find(node_without_monad.begin(), node_without_monad.end(), anf_out);
    if (iter != inputs_.end()) {
      MS_LOG(INFO) << "Add graph output: " << prev_while_node_->fullname_with_scope();
      auto ex = prev_cond_to_ex_[prev_after_cond_map_[iter - inputs_.begin()]];
      for (size_t i = 0; i < ex.size(); i++) {
        auto handle = while_output_handle_cache_[prev_while_node_]->at(ex[i]);
        auto op = handle.op;
        MS_LOG(INFO) << "op name: " << op->GetName() << ", op type: " << op->GetOpType()
                     << ", out_name: " << handle.out;
        graph_outputs_.emplace_back(*op, handle.out);
      }
    } else if (it_dy != node_without_monad.end()) {
      auto idx = it_dy - node_without_monad.begin();
      auto main_idx = dynamic_shape_node_prev_idx_cache_[idx];
      auto handle = dynamic_shape_prev_handle_cache_[main_idx];
      auto op = handle.op;
      MS_LOG(INFO) << "op name: " << op->GetName() << ", op type: " << op->GetOpType() << ", out_name: " << handle.out;
      (void)graph_outputs_.emplace_back(*op, handle.out);
    } else {
      // common parameter case
      auto op = Convert(anf_out);
      if (op != nullptr) {
        MS_LOG(INFO) << "op name: " << op->GetName() << ", op type: " << op->GetOpType();
        (void)graph_outputs_.emplace_back(*op, "");
      }
    }
    return;
  }

  MS_LOG(INFO) << "Add graph output: " << anf_out->fullname_with_scope();
  auto it = out_handle_cache_.find(anf_out.get());
  if (it != out_handle_cache_.end()) {
    // For dataset graph mode, input parameter is converted to a "iterator_get_next:yn" OutHandler.
    OutHandler handle = it->second;
    auto op = handle.op;
    MS_LOG(INFO) << "op name: " << op->GetName() << ", op type: " << op->GetOpType() << ", out_name: " << handle.out;
    graph_outputs_.emplace_back(make_pair(*op, handle.out));
  } else {
    // common parameter case
    auto op = Convert(anf_out);
    if (op != nullptr) {
      MS_LOG(INFO) << "op name: " << op->GetName() << ", op type: " << op->GetOpType();
      graph_outputs_.emplace_back(std::make_pair(*op, ""));
    }
  }
  return;
}

void SetupDatasetIterGetNextNode(const OperatorPtr &op) {
  if (ConfigManager::GetInstance().dataset_mode() == DS_SINK_MODE) {
    DatasetGraphParam param = ConfigManager::GetInstance().dataset_param();
    size_t output_num = param.ge_types().size();
    MS_LOG(INFO) << "Set iterator_getnext op's output num = " << output_num << ".";
    // set iterator_getnext op's output num
    shared_ptr<ge::op::GetNext> iter_getnext = std::static_pointer_cast<ge::op::GetNext>(op);
    (void)iter_getnext->create_dynamic_output_y(static_cast<unsigned int>(output_num));

    for (uint32_t i = 0; i < output_num; i++) {
      ge::TensorDesc desc(GeShape(param.shapes()[i]), ge::FORMAT_NCHW, (ge::DataType)param.ge_types()[i]);
      // we don't SetRealDimCnt here since GE do not use this output's real-dim
      (void)iter_getnext->update_dynamic_output_desc_y((i), desc);
    }
  }
  return;
}

void DfGraphConvertor::CacheWhileGraph(CNodePtr cnode) {
  if (while_graph_cache_.find(cnode) != while_graph_cache_.end()) {
    return;
  }
  auto partial_node = cnode->input(0);
  auto graph_node = partial_node->cast<CNodePtr>()->input(1)->cast<ValueNodePtr>();
  MS_EXCEPTION_IF_NULL(graph_node);
  FuncGraphPtr cond_graph = graph_node->value()->cast<FuncGraphPtr>();
  const auto &cond_set = cond_graph->nodes();
  for (auto beg = cond_set.begin(); beg != cond_set.end(); beg++) {
    if (!((*beg)->isa<CNode>())) {
      continue;
    }
    auto c_beg = (*beg)->cast<CNodePtr>();
    if (IsPartialSuccNode(c_beg) && c_beg->inputs().size() == SWITCH_INPUT_SIZE &&
        IsPartialCNode(c_beg->input(SWITCH_BODY_INDEX)) && IsPartialCNode(c_beg->input(SWITCH_AFTER_INDEX)) &&
        GetCNodeFuncName(c_beg) == prim::kPrimSwitch->name()) {
      while_graph_cache_[cnode] = {c_beg->input(1), c_beg->input(SWITCH_BODY_INDEX), c_beg->input(SWITCH_AFTER_INDEX)};
    }
  }
}

std::vector<Operator> DfGraphConvertor::GetWhileBodyOutputs() {
  std::vector<Operator> outputs;

  const auto &node = anf_graph_->get_return()->input(1);
  AnfNodePtr real_ret = node;
  while (real_ret->isa<CNode>() && GetCNodeTargetFuncName(real_ret->cast<CNodePtr>()) == prim::kPrimDepend->name()) {
    real_ret = real_ret->cast<CNodePtr>()->input(1);
  }

  // skip input of UMonad, IOMonad
  if (HasAbstractMonad(real_ret)) {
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
  std::vector<AnfNodePtr> inputs(in0->inputs().begin() + INPUT_OFFSET, in0->inputs().end());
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

    if (HasAbstractUMonad(j) || HasAbstractIOMonad(j) || IsDynamicShapeNode(j)) {
      continue;
    }
    if (j->isa<Parameter>()) {
      size_t idx = find(inputs_.begin(), inputs_.end(), j) - inputs_.begin();
      size_t app_size = 0;
      for (auto it = call_index_to_tuple_.begin(); it != call_index_to_tuple_.end(); it++) {
        auto tuple_idx = it->first;
        if (tuple_idx < static_cast<size_t>(idx)) {
          app_size += it->second->first.size() - 1;
        } else {
          break;
        }
      }
      if (call_index_to_tuple_.find(idx) != call_index_to_tuple_.end()) {
        auto tuple_in = call_index_to_tuple_[idx];
        for (size_t ti = 0; i < tuple_in->first.size(); i++) {
          MS_LOG(INFO) << "while body graph: link op: " << j->ToString()
                       << "'s index in graph: " << anf_graph_->ToString() << " from original  " << idx << " to new "
                       << idx + app_size + ti << " because of tuple node";
          auto op = while_subgraph_input_ph_[idx + app_size + ti];
          MS_LOG(INFO) << "set body output: " << op->GetOpType();
          outputs.push_back(*op);
        }
        continue;
      }
      MS_LOG(INFO) << "while body graph: link op: " << j->ToString() << "'s index in graph: " << anf_graph_->ToString()
                   << " from original  " << idx << " to new " << idx + app_size << " because of tuple node";
      auto op = while_subgraph_input_ph_[idx + app_size];
      MS_LOG(INFO) << "set body output: " << op->GetOpType();
      outputs.push_back(*op);
    } else {
      auto op = Convert(j);
      MS_LOG(INFO) << "set body output: " << op->GetOpType();
      outputs.push_back(*op);
    }
  }

  MS_LOG(INFO) << "get while body outputs size: " << outputs.size();
  return outputs;
}

void DfGraphConvertor::BuildWhileSubGraph() {
  // set up dependencies
  MS_LOG(DEBUG) << "set up dependencies";
  auto nodes = GetOrderedCNodes(anf_graph_, while_cond_node_);
  auto in_size = inputs_.size();
  while_subgraph_input_ph_.clear();
  std::vector<Operator> graph_in;
  auto input_handle = call_input_handle_cache_[cur_while_node_];
  if (graph_type_ == GraphType::cond) {
    size_t ex_idx = 0;
    for (size_t i = 0; i < in_size; i++) {
      for (size_t j = 0; j < cond_to_ex_[i].size(); j++) {
        auto op = std::make_shared<ge::op::Data>();
        auto node = input_handle->at(ex_idx).node;
        UpdateDataOpDesc(node, op);
        auto adpt = FindAdapter(kNameParam, training_);
        adpt->updateOutputDesc(op, node->Shape(), node->Type(), node);
        op->set_attr_index(ex_idx);
        ex_idx++;
        while_subgraph_input_ph_.push_back(op);
        graph_in.push_back(*op);
      }
    }
  } else if (graph_type_ == GraphType::body) {
    for (size_t i = 0; i < in_size; i++) {
      auto ex = cond_to_ex_[body_cond_map_[i]];
      for (size_t j = 0; j < ex.size(); j++) {
        auto op = std::make_shared<ge::op::Data>();
        auto idx = ex[j];
        auto node = input_handle->at(idx).node;
        UpdateDataOpDesc(node, op);
        auto adpt = FindAdapter(kNameParam, training_);
        adpt->updateOutputDesc(op, node->Shape(), node->Type(), node);
        op->set_attr_index(idx);
        while_subgraph_input_ph_.push_back(op);
        graph_in.push_back(*op);
      }
    }
  }

  auto call_it = std::find_if(nodes.begin(), nodes.end(),
                              [](const AnfNodePtr it) { return IsPartialSuccNode(it) && IsWhileNode(it); });
  if (call_it != nodes.end()) {
    call_node_in_while_body_ = *call_it;
  }
  AnfNodePtr real_ret = anf_graph_->get_return()->input(1);
  while (real_ret->isa<CNode>() && GetCNodeTargetFuncName(real_ret->cast<CNodePtr>()) == prim::kPrimDepend->name()) {
    real_ret = real_ret->cast<CNodePtr>()->input(1);
  }
  for (auto &it : nodes) {
    if (it->isa<CNode>() && IsCaseNode(it->cast<CNodePtr>())) {
      auto node = it->cast<CNodePtr>();
      auto input_node = node->input(0)->cast<CNodePtr>();
      GetCaseNodeInput(node, input_node);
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
  if (graph_type_ == GraphType::cond) {
    if (op_cache_.find(while_cond_node_.get()) == op_cache_.end()) {
      return;
    }
    graph_name += "_cond_graph";
    graph_out.push_back(*(op_cache_[while_cond_node_.get()]));
  } else {
    graph_name += "_body_graph";
    graph_out = GetWhileBodyOutputs();
  }
  if (error_ == 0) {
    if (df_graph_->GetName() != graph_name) {
      MS_LOG(INFO) << "convert anf graph name : " << df_graph_->GetName() << " to df graph name: " << graph_name;
    }
    df_graph_ = make_shared<DfGraph>(graph_name);
  } else {
    return;
  }
  MS_LOG(INFO) << "set while sub graph input num: " << graph_in.size();
  MS_LOG(INFO) << "set while sub graph outut num: " << graph_out.size();

  compute_sout_ << "}" << endl;
  df_graph_->SetInputs(graph_in).SetOutputs(graph_out);
}

void DfGraphConvertor::BuildWhileAfterSubGraph() {
  // update tuple_out_handle_cache_
  UpdateTupleOutCache();
  // set up dependencies
  MS_LOG(DEBUG) << "set up dependencies";
  auto nodes = GetOrderedCNodes(anf_graph_);
  for (auto &it : nodes) {
    if (IsWhileNode(it)) {
      GetCallNodeInputs(it->cast<CNodePtr>());
      if (it->isa<CNode>() && IsWhileNode(it->cast<CNodePtr>())) {
        auto node = it->cast<CNodePtr>();
        CacheWhileGraph(node);
        GetCallNodeInputs(node);
        auto while_graph = while_graph_cache_[node];
        SetParamIndexMap(while_graph);
        after_call_index_to_tuple_ = GetCallIndexTuple(GraphType::after);
      }
    }
    if (HasAbstractUMonad(it) || HasAbstractIOMonad(it)) {
      continue;
    }
    SetNodeInput(it);
    SetOpControlInput(it);
    SetSubgraph(it);
    UpdateOpDesc(it);
  }
  if (cur_while_node_) {
    // convert after graph
    MS_LOG(INFO) << "convert while after begin...";
    auto while_graph = while_graph_cache_[cur_while_node_];
    auto after_graph_node = while_graph[2];
    ConvertWhileAfter(after_graph_node);
    MS_LOG(INFO) << "convert while after end...";
  }

  MS_LOG(DEBUG) << "trace output";
  if (graph_outputs_.empty()) {
    TraceOutput(anf_graph_->get_return()->input(1));
  }
  compute_sout_ << "}" << endl;
  return;
}

std::map<size_t, std::shared_ptr<InputBranchPair>> DfGraphConvertor::GetCallIndexTuple(GraphType graph_type) {
  std::map<size_t, std::shared_ptr<InputBranchPair>> call_tuple;
  if (graph_type == GraphType::body) {
    ParamIndexMap cond_body_map;
    for (auto &i : body_cond_map_) {
      cond_body_map[i.second] = i.first;
    }
    for (auto &i : call_index_to_tuple_) {
      if (cond_body_map.find(i.first) == cond_body_map.end()) {
        continue;
      }
      auto idx = cond_body_map[i.first];
      MS_LOG(INFO) << "tuple node index is " << idx << " in graph: " << anf_graph_->ToString() << "'s body graph";
      call_tuple[idx] = i.second;
    }
  } else if (graph_type == GraphType::after) {
    ParamIndexMap cond_after_map;
    for (auto &i : after_cond_map_) {
      cond_after_map[i.second] = i.first;
    }
    for (auto &i : call_index_to_tuple_) {
      if (cond_after_map.find(i.first) == cond_after_map.end()) {
        continue;
      }
      auto idx = cond_after_map[i.first];
      MS_LOG(INFO) << "tuple node index is " << idx << " in graph: " << anf_graph_->ToString() << "'s after graph";
      call_tuple[idx] = i.second;
    }
  }
  return call_tuple;
}

void DfGraphConvertor::ConvertWhileBody(AnfNodePtr node) {
  if (!node->isa<CNode>() || GetCNodeFuncName(node->cast<CNodePtr>()) != prim::kPrimPartial->name()) {
    return;
  }
  MS_LOG(INFO) << "begin to convert while node body graph";
  auto graph_node = node->cast<CNodePtr>()->input(1)->cast<ValueNodePtr>();
  MS_EXCEPTION_IF_NULL(graph_node);
  FuncGraphPtr anf_graph = graph_node->value()->cast<FuncGraphPtr>();
  DfGraphConvertor converter(anf_graph);
  converter.use_inputs_ = true;

  std::vector<AnfNodePtr> inputs;
  const auto &params = anf_graph->parameters();
  for (auto it = params.begin(); it != params.end(); it++) {
    if (HasAbstractUMonad(*it) || HasAbstractIOMonad(*it) || IsDynamicShapeNode(*it)) {
      continue;
    }
    inputs.push_back(*it);
  }
  converter.inputs_ = inputs;

  converter.graph_type_ = GraphType::body;
  converter.cur_while_node_ = cur_while_node_;
  converter.body_cond_map_ = body_cond_map_;
  converter.call_index_to_tuple_ = GetCallIndexTuple(GraphType::body);
  converter.cond_to_ex_ = cond_to_ex_;
  converter.call_input_handle_cache_ = call_input_handle_cache_;
  converter.ConvertAllNode().BuildWhileSubGraph();
  while_dfgraph_cache_[cur_while_node_]->push_back(*(converter.df_graph_));
  std::string name = graph_node->ToString() + "_ge_graph.dot";
  if (MsContext::GetInstance()->get_param<bool>(MS_CTX_SAVE_GRAPHS_FLAG)) {
    converter.DrawComputeGraph(name);
  }
  MS_LOG(INFO) << "convert while node body graph end";
  return;
}

void DfGraphConvertor::SetParamIndexMap(const std::vector<AnfNodePtr> &graphs) {
  auto cond_graph_node = graphs.at(0);
  auto cond_graph = cond_graph_node->func_graph();
  const auto &cond_params = cond_graph->parameters();
  std::vector<AnfNodePtr> c_params;
  std::vector<AnfNodePtr> c_params_whthout_monad;
  size_t orig_idx = 0;
  size_t ex_idx = 0;
  cond_to_ex_.clear();
  for (size_t i = 0; i < cond_params.size(); i++) {
    auto param = cond_params[i];
    if (HasAbstractMonad(param)) {
      continue;
    }
    c_params_whthout_monad.push_back(param);
    if (IsDynamicShapeNode(param)) {
      continue;
    }
    if (call_index_to_tuple_.find(i) != call_index_to_tuple_.end()) {
      auto size = call_index_to_tuple_[i]->first.size();
      for (size_t j = 0; j < size; j++) {
        cond_to_ex_[orig_idx].push_back(ex_idx);
        ex_idx++;
      }
    } else {
      cond_to_ex_[orig_idx].push_back(ex_idx);
      ex_idx++;
    }
    c_params.push_back(param);
    orig_idx++;
  }

  auto body_graph_node = graphs.at(1);
  if (!body_graph_node->isa<CNode>()) {
    return;
  }
  auto body_graph_node_inputs = body_graph_node->cast<CNodePtr>()->inputs();
  std::vector<AnfNodePtr> body_params;
  for (auto it = body_graph_node_inputs.begin() + 2; it != body_graph_node_inputs.end(); it++) {
    if (HasAbstractMonad(*it) || IsDynamicShapeNode(*it)) {
      continue;
    }
    body_params.push_back(*it);
  }

  for (size_t i = 0; i < body_params.size(); i++) {
    auto p = body_params[i];
    size_t idx = find(c_params.begin(), c_params.end(), p) - c_params.begin();
    body_cond_map_[i] = idx;
    MS_LOG(INFO) << "body_cond_map_'s key: " << i << " value: " << idx;
  }

  auto after_graph_node = graphs.at(2);
  if (!after_graph_node->isa<CNode>()) {
    return;
  }
  auto after_graph_node_inputs = after_graph_node->cast<CNodePtr>()->inputs();
  std::vector<AnfNodePtr> after_params;
  std::vector<AnfNodePtr> after_params_without_monad;
  for (auto it = after_graph_node_inputs.begin() + 2; it != after_graph_node_inputs.end(); it++) {
    if (HasAbstractMonad(*it)) {
      continue;
    }
    after_params_without_monad.push_back(*it);
    if (IsDynamicShapeNode(*it)) {
      continue;
    }
    after_params.push_back(*it);
  }

  for (size_t i = 0; i < after_params.size(); i++) {
    auto p = after_params[i];
    size_t idx = find(c_params.begin(), c_params.end(), p) - c_params.begin();
    after_cond_map_[i] = idx;
    MS_LOG(INFO) << "after_cond_map_'s key: " << i << " value: " << idx;
  }
  dynamic_shape_node_idx_cache_.clear();
  for (size_t i = 0; i < after_params_without_monad.size(); i++) {
    auto node = after_params_without_monad[i];
    if (!IsDynamicShapeNode(node)) {
      continue;
    }
    auto main_idx =
      std::find(c_params_whthout_monad.begin(), c_params_whthout_monad.end(), node) - c_params_whthout_monad.begin();
    dynamic_shape_node_idx_cache_[i] = main_idx;
    MS_LOG(INFO) << "dynamic_shape_node_idx_cache_'s key: " << i << " value: " << main_idx;
  }
  return;
}

void DfGraphConvertor::ConvertWhileCond(AnfNodePtr node) {
  MS_LOG(INFO) << "begin to convert while node cond graph";
  auto func_graph = node->func_graph();

  DfGraphConvertor converter(func_graph);
  converter.use_inputs_ = true;

  std::vector<AnfNodePtr> inputs;
  const auto &params = func_graph->parameters();
  for (auto it = params.begin(); it != params.end(); it++) {
    if (HasAbstractUMonad(*it) || HasAbstractIOMonad(*it) || IsDynamicShapeNode(*it)) {
      continue;
    }

    inputs.push_back(*it);
  }
  converter.inputs_ = inputs;

  converter.graph_type_ = GraphType::cond;
  converter.cur_while_node_ = cur_while_node_;
  converter.while_cond_node_ = node;
  converter.call_index_to_tuple_ = call_index_to_tuple_;
  converter.cond_to_ex_ = cond_to_ex_;
  converter.call_input_handle_cache_ = call_input_handle_cache_;
  converter.ConvertAllNode().BuildWhileSubGraph();

  while_dfgraph_cache_[cur_while_node_]->push_back(*(converter.df_graph_));
  std::string name = func_graph->ToString() + "_ge_graph.dot";
  if (MsContext::GetInstance()->get_param<bool>(MS_CTX_SAVE_GRAPHS_FLAG)) {
    converter.DrawComputeGraph(name);
  }
  MS_LOG(INFO) << "convert while node cond graph end";
  return;
}

void DfGraphConvertor::SetWhileOutputHanle(OperatorPtr prev_while_op) {
  if (while_output_handle_cache_.find(prev_while_node_) != while_output_handle_cache_.end()) {
    return;
  }
  auto out_handler = std::make_shared<std::vector<OutHandler>>();
  string str = "output";
  for (size_t i = 0; i < prev_while_node_out_size_; i++) {
    out_handler->emplace_back(prev_while_op, str + std::to_string(i),
                              prev_while_node_);  // it is not sure that index start from 0 or 1
  }
  while_output_handle_cache_[prev_while_node_] = out_handler;
  return;
}

void DfGraphConvertor::ConvertWhileAfter(AnfNodePtr node) {
  if (!node->isa<CNode>() || GetCNodeFuncName(node->cast<CNodePtr>()) != prim::kPrimPartial->name()) {
    return;
  }
  MS_LOG(INFO) << "begin to convert while node after graph";
  auto graph_node = node->cast<CNodePtr>()->input(1)->cast<ValueNodePtr>();
  MS_EXCEPTION_IF_NULL(graph_node);
  FuncGraphPtr anf_graph = graph_node->value()->cast<FuncGraphPtr>();
  DfGraphConvertor converter(anf_graph);
  converter.use_inputs_ = true;

  std::vector<AnfNodePtr> inputs;
  const auto &params = anf_graph->parameters();
  for (auto it = params.begin(); it != params.end(); it++) {
    if (HasAbstractUMonad(*it) || HasAbstractIOMonad(*it) || IsDynamicShapeNode(*it)) {
      continue;
    }
    inputs.push_back(*it);
  }
  converter.inputs_ = inputs;

  converter.graph_type_ = GraphType::after;
  converter.prev_after_cond_map_ = after_cond_map_;
  converter.prev_while_node_ = cur_while_node_;
  converter.prev_while_node_out_size_ = cur_while_node_out_size_;
  converter.dynamic_shape_prev_handle_cache_ = dynamic_shape_handle_cache_;
  converter.dynamic_shape_node_prev_idx_cache_ = dynamic_shape_node_idx_cache_;
  auto while_op = Convert(converter.prev_while_node_);
  converter.SetWhileOutputHanle(while_op);
  converter.call_index_to_tuple_ = after_call_index_to_tuple_;
  converter.prev_cond_to_ex_ = cond_to_ex_;

  converter.ConvertAllNode().BuildWhileAfterSubGraph();
  std::string name = graph_node->ToString() + "_ge_graph.dot";
  if (MsContext::GetInstance()->get_param<bool>(MS_CTX_SAVE_GRAPHS_FLAG)) {
    converter.DrawComputeGraph(name);
  }
  MS_LOG(INFO) << "add while after graph " << converter.graph_const_inputs_.size()
               << " const inputs to main graph const inputs";
  std::transform(converter.graph_const_inputs_.begin(), converter.graph_const_inputs_.end(),
                 std::back_inserter(graph_const_inputs_), [](OperatorPtr x) { return x; });

  graph_outputs_ = converter.graph_outputs_;
  MS_LOG(INFO) << "convert while node after graph end";

  return;
}

void DfGraphConvertor::ConvertWhileNode(CNodePtr node) {
  // "while_in_while" is not allowed
  if (IsSubGraph()) {
    return;
  }

  auto while_graph = while_graph_cache_[node];
  cur_while_node_ = node;

  GetCallNodeInputs(node);
  auto &while_inputs = *(call_input_handle_cache_[node]);
  cur_while_node_out_size_ = while_inputs.size();
  while_dfgraph_cache_[node] = std::make_shared<std::vector<DfGraph>>();
  // convert cond graph
  MS_LOG(INFO) << "convert while cond begin...";
  auto cond_graph_node = while_graph[0];
  ConvertWhileCond(cond_graph_node);
  MS_LOG(INFO) << "convert while cond end...";

  // convert body graph
  MS_LOG(INFO) << "convert while body begin...";
  auto body_graph_node = while_graph[1];
  ConvertWhileBody(body_graph_node);
  MS_LOG(INFO) << "convert while body end...";

  OpAdapterPtr adpt = FindAdapter(node, training_);
  if (adpt == nullptr) {
    MS_LOG(DEBUG) << "Not found adapter";
    return;
  }

  // convert while node
  OperatorPtr op = Convert(node);
  adpt->setSubgraph(op, while_dfgraph_cache_[node]);

  return;
}

void DfGraphConvertor::SetCaseInAbnormalGraph(CNodePtr cnode, std::vector<AnfNodePtr> &case_inputs,
                                              std::shared_ptr<std::vector<DfGraph>> df_branches) {
  auto bnode = cnode->input(0)->cast<CNodePtr>()->input(2);
  std::vector<AnfNodePtr> inputs;
  std::vector<AnfNodePtr> branches;

  if (bnode->isa<Parameter>()) {
    auto idx = std::find(inputs_.begin(), inputs_.end(), bnode) - inputs_.begin();
    if (call_index_to_tuple_.find(idx) == call_index_to_tuple_.end()) {
      MS_LOG(ERROR) << "case's inputs and branches can not be found from " << idx
                    << "(st/nd/rd/th) input without monad and dynamic shape in graph: " << anf_graph_->ToString();
      return;
    }
    auto input_branches = call_index_to_tuple_[idx];
    for (auto &handler : input_branches->first) {
      inputs.push_back(handler.node);
    }
    branches = input_branches->second;
  } else {
    auto cbnode = bnode->cast<CNodePtr>();

    for (size_t i = 1; i < cbnode->inputs().size(); i++) {
      if (!cbnode->input(i)->isa<CNode>()) {
        branches.push_back(cbnode->input(i));
        continue;
      }

      auto branch_node = cbnode->input(i)->cast<CNodePtr>();
      branches.push_back(branch_node->input(1));
      for (size_t j = 2; j < branch_node->inputs().size(); j++) {
        if (std::find(inputs.begin(), inputs.end(), branch_node->input(j)) == inputs.end()) {
          inputs.push_back(branch_node->input(j));
        }
      }
    }
  }

  for (size_t i = 0; i < inputs.size(); i++) {
    case_inputs.push_back(inputs[i]);
  }
  for (size_t i = 1; i < cnode->inputs().size(); i++) {
    auto node = cnode->input(i);
    if (HasAbstractMonad(node)) {
      continue;
    }
    case_inputs.push_back(node);
    case_call_input_size_++;
  }
  for (size_t i = 0; i < branches.size(); i++) {
    ProcessSubgraph(branches[i], case_inputs);
  }
  for (size_t i = 0; i < branches.size(); i++) {
    df_branches->emplace_back(branches_map_[branches[i].get()]);
  }
  return;
}

void DfGraphConvertor::SetSubgraph(AnfNodePtr node) {
  if (!node->isa<CNode>()) {
    return;
  }
  MS_LOG(INFO) << "set sub graph begin";
  auto cnode = node->cast<CNodePtr>();
  if (IsWhileNode(cnode)) {
    CacheWhileGraph(cnode);
    ConvertWhileNode(cnode);
    MS_LOG(INFO) << "set sub graph end....";
    return;
  }

  if (!IsCaseNode(cnode)) {
    MS_LOG(INFO) << "set sub graph end....";
    return;
  }
  std::vector<AnfNodePtr> case_inputs;
  std::shared_ptr<std::vector<DfGraph>> df_branches = std::make_shared<std::vector<DfGraph>>();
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
      for (size_t j = 2; j < branch_node->inputs().size(); j++) {
        if (std::find(case_inputs.begin(), case_inputs.end(), branch_node->input(j)) == case_inputs.end()) {
          case_inputs.emplace_back(branch_node->input(j));
        }
      }
    }
    for (size_t i = 1; i < bnode->inputs().size(); i++) {
      ProcessSubgraph(bnode->input(i), case_inputs);
    }
    for (size_t i = 1; i < bnode->inputs().size(); i++) {
      df_branches->emplace_back(branches_map_[bnode->input(i).get()]);
    }
  } else {
    SetCaseInAbnormalGraph(cnode, case_inputs, df_branches);
  }
  if (op_cache_.find(node.get()) == op_cache_.end()) {
    return;
  }

  OpAdapterPtr adpt = FindAdapter(node, training_);
  if (adpt == nullptr) {
    MS_LOG(DEBUG) << "Not found adapter";
    return;
  }

  OperatorPtr op = Convert(node);
  adpt->setSubgraph(op, 0, df_branches);
  MS_LOG(INFO) << "set sub graph end....";
  return;
}

void DfGraphConvertor::GetCaseNodeInputInSubGraph(const CNodePtr node, const CNodePtr input_node,
                                                  std::shared_ptr<std::vector<OutHandler>> tuple_items) {
  auto bnode = input_node->input(2);
  std::vector<AnfNodePtr> inputs{bnode};
  std::copy(node->inputs().begin() + 1, node->inputs().end(), std::back_inserter(inputs));
  for (size_t i = 0; i < inputs.size(); i++) {
    auto input = inputs[i];
    if (HasAbstractMonad(input)) {
      continue;
    }
    if (input->isa<Parameter>() ||
        (input->isa<CNode>() && GetCNodeTargetFuncName(input->cast<CNodePtr>()) == prim::kPrimMakeTuple->name())) {
      std::vector<AnfNodePtr> in_vec;
      if (input->isa<Parameter>()) {
        in_vec.push_back(input);
      } else {
        auto cinput = input->cast<CNodePtr>();
        MS_EXCEPTION_IF_NULL(cinput);
        for (size_t j = 1; j < cinput->inputs().size(); j++) {
          if (!cinput->input(j)->isa<CNode>()) {
            continue;
          }
          auto branch_node = cinput->input(i)->cast<CNodePtr>();
          for (size_t k = 2; k < branch_node->inputs().size(); k++) {
            if (std::find(in_vec.begin(), in_vec.end(), branch_node->input(k)) == in_vec.end()) {
              in_vec.push_back(branch_node->input(k));
            }
          }
        }
      }
      for (auto in : in_vec) {
        auto idx = std::find(inputs_.begin(), inputs_.end(), in) - inputs_.begin();
        size_t app_size = 0;

        for (auto it = call_index_to_tuple_.begin(); it != call_index_to_tuple_.end(); it++) {
          auto tuple_idx = it->first;
          if (tuple_idx < static_cast<size_t>(idx)) {
            app_size += it->second->first.size() - 1;
          } else {
            break;
          }
        }
        auto st = idx + app_size;
        if (call_index_to_tuple_.find(idx) == call_index_to_tuple_.end()) {
          tuple_items->emplace_back(while_subgraph_input_ph_[st], "");
          MS_LOG(INFO) << "while sub graph: get case: " << node->ToString()
                       << "'s input index in graph: " << anf_graph_->ToString() << " from original " << idx
                       << " to new " << st << " because of prev tuple node";
          continue;
        }
        for (size_t cti = 0; cti < call_index_to_tuple_[idx]->first.size(); cti++) {
          tuple_items->emplace_back(while_subgraph_input_ph_[st + cti], "");
          MS_LOG(INFO) << "while sub graph: get case: " << node->ToString()
                       << "'s input index in graph: " << anf_graph_->ToString() << " from original " << idx
                       << " to new " << st + cti << " because of prev tuple node";
        }
        MS_LOG(INFO) << "while sub graph: get case: " << node->ToString()
                     << "'s input tuple node: " << bnode->ToString()
                     << "'s input size: " << call_index_to_tuple_[idx]->first.size() << " because of prev tuple node"
                     << "in graph: " << anf_graph_->ToString();
      }
    } else {
      tuple_items->push_back(GetHandler(input));
    }
  }
  MS_LOG(INFO) << "tuple input size of case in sub graph is " << tuple_items->size();
  return;
}

void DfGraphConvertor::GetCaseNodeInput(const CNodePtr node, const CNodePtr input_node) {
  if (case_input_handle_cache_.find(node.get()) != case_input_handle_cache_.end()) {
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
    GetCaseNodeInputInSubGraph(node, input_node, tuple_items);
  } else {
    MS_LOG(ERROR) << "case in after graph is not supported.";
    return;
  }

  tuple_out_handle_cache_[make_tuple_node.get()] = tuple_items;

  std::shared_ptr<std::vector<AnfNodePtr>> case_input_items = std::make_shared<std::vector<AnfNodePtr>>();
  case_input_items->emplace_back(case_index_iter);
  case_input_items->emplace_back(make_tuple_iter);
  case_input_handle_cache_[node.get()] = case_input_items;
}

std::shared_ptr<InputBranchPair> DfGraphConvertor::GetTuleInputBranchesPair(const CNodePtr node) {
  auto ans = std::make_shared<InputBranchPair>();
  std::vector<OutHandler> inputs;
  std::vector<AnfNodePtr> branches;
  for (size_t i = 1; i < node->inputs().size(); i++) {
    auto item = node->input(i);
    if (IsPartialCNode(item)) {
      auto partial_node = item->cast<CNodePtr>();
      branches.emplace_back(partial_node->input(1));
      for (size_t j = 2; j < partial_node->inputs().size(); j++) {
        auto prev = partial_node->input(j);
        prev = GetRealInputNode(partial_node, prev);
        if (prev == nullptr) {
          continue;
        }
        if (HasAbstractMonad(prev)) {
          continue;
        }
        OutHandler handle = GetHandler(prev);
        inputs.push_back(handle);
      }
    } else if (item->isa<ValueNode>()) {
      branches.emplace_back(item);
    }
  }
  ans->first = inputs;
  ans->second = branches;
  return ans;
}

void DfGraphConvertor::GetCallNodeInputs(const CNodePtr node) {
  if (call_input_handle_cache_.find(node) != call_input_handle_cache_.end()) {
    return;
  }
  MS_LOG(INFO) << "begin to get call node inputs.";
  auto call_input_items = std::make_shared<std::vector<OutHandler>>();
  auto in0 = node->input(0)->cast<CNodePtr>();
  size_t ph_idx = 0;
  size_t real_idx = 0;
  dynamic_shape_handle_cache_.clear();
  auto node_without_monad = GetGraphParamsWithoutMonad(anf_graph_->parameters());
  std::vector<AnfNodePtr> inputs(in0->inputs().begin() + INPUT_OFFSET, in0->inputs().end());
  size_t partial_input_size = inputs.size();
  std::copy(node->inputs().begin() + 1, node->inputs().end(), std::back_inserter(inputs));

  for (size_t i = 0; i < inputs.size(); i++) {
    auto j = inputs[i];
    CNodePtr cur = nullptr;
    if (i < partial_input_size) {
      cur = in0;
    } else {
      cur = node;
    }
    j = GetRealInputNode(cur, j);
    if (j == nullptr) {
      continue;
    }
    if (HasAbstractMonad(j)) {
      continue;
    }

    if (IsDynamicShapeNode(j)) {
      MS_LOG(INFO) << "dynamic shape node :" << j->DebugString() << " in call node's " << ph_idx
                   << "(st/nd/rd/th) input without monad in graph: " << anf_graph_->ToString();
      if (j->isa<Parameter>() && IsAfterGraph() && !dynamic_shape_prev_handle_cache_.empty()) {
        auto param_idx =
          std::find(node_without_monad.begin(), node_without_monad.end(), j) - node_without_monad.begin();
        auto argu_idx = dynamic_shape_node_prev_idx_cache_[param_idx];
        dynamic_shape_handle_cache_[ph_idx] = dynamic_shape_prev_handle_cache_[argu_idx];
        MS_LOG(INFO) << "dynamic shape node :" << j->DebugString() << " in call node's " << ph_idx
                     << "(st/nd/rd/th) input without monad in graph: " << anf_graph_->ToString()
                     << " is passed from father graph's " << argu_idx << "(st/nd/rd/th) input without monad";
      } else {
        dynamic_shape_handle_cache_[ph_idx] = GetHandler(j);
      }
      ph_idx++;
      continue;
    }

    if (IsNormalGraph() && j->isa<CNode>() &&
        GetCNodeTargetFuncName(j->cast<CNodePtr>()) == prim::kPrimMakeTuple->name()) {
      std::shared_ptr<InputBranchPair> ib = nullptr;
      if (call_index_to_tuple_.find(real_idx) != call_index_to_tuple_.end()) {
        ib = call_index_to_tuple_[real_idx];
      } else {
        ib = GetTuleInputBranchesPair(j->cast<CNodePtr>());
        call_index_to_tuple_[real_idx] = ib;
      }
      std::copy(ib->first.begin(), ib->first.end(), std::back_inserter(*call_input_items));
    } else if (IsAfterGraph() && j->isa<Parameter>()) {
      auto iter = std::find(inputs_.begin(), inputs_.end(), j);
      if (iter != inputs_.end()) {
        auto idx = iter - inputs_.begin();
        auto ex = prev_cond_to_ex_[prev_after_cond_map_[idx]];
        MS_LOG(INFO) << "idx : " << idx << " ex size: " << ex.size();
        for (size_t ei = 0; ei < ex.size(); ei++) {
          auto handle = while_output_handle_cache_[prev_while_node_]->at(ex[ei]);
          call_input_items->emplace_back(handle.op, handle.out, *iter);
        }
        ph_idx++;
        real_idx++;
        continue;
      }
    } else {
      call_input_items->push_back(GetHandler(j));
    }
    ph_idx++;
    real_idx++;
  }

  call_input_handle_cache_[node] = call_input_items;
  MS_LOG(INFO) << "get call node " << node->ToString() << "'s input size: " << call_input_items->size();
  MS_LOG(INFO) << "get call node inputs end.";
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
      string name = handle.op->GetName();
      if (vars_.count(name) && (vars_[name] != nullptr)) {
        (*it.second)[i] = OutHandler(vars_[name], handle.out, handle.node);
        MS_LOG(INFO) << "update tuple_out_handle_cache_ " << name;
      }
    }
  }
}

void DfGraphConvertor::UpdateCallInputHandleCache() {
  for (auto &i : call_input_handle_cache_) {
    auto &vec = *(i.second);
    for (auto &j : vec) {
      if (j.op == nullptr) {
        continue;
      }
      auto name = j.op->GetName();
      if (vars_.count(name) && (vars_[name] != nullptr)) {
        j.op = vars_[name];
        MS_LOG(INFO) << "update call input handle: " << name;
      }
    }
  }
}

bool DfGraphConvertor::SetGraphInputs(std::vector<Operator> &inputs) {
  if (ConfigManager::GetInstance().dataset_mode() == DS_SINK_MODE) {
    inputs.push_back(*dataset_iter_getnext_);
  } else {
    auto params = anf_graph_->parameters();
    if (use_inputs_) {
      params = inputs_;
      auto anf_params = anf_graph_->parameters();
      std::vector<AnfNodePtr> anf_params_without_monad;
      for (auto param : anf_params) {
        if (HasAbstractMonad(param)) {
          continue;
        }
        anf_params_without_monad.push_back(param);
      }
      for (size_t i = 0; i < params.size() - case_call_input_size_; i++) {
        for (size_t j = 0; j < anf_params_without_monad.size(); j++) {
          if (TransformUtil::NormOpName(params[i]->ToString()) ==
              TransformUtil::NormOpName(anf_params_without_monad[j]->ToString())) {
            params[i] = anf_params_without_monad[j];
          }
        }
      }
      MS_LOG(INFO) << "set graph: " << anf_graph_->ToString()
                   << "'s input using inputs end, the case call input size: " << case_call_input_size_;
      auto r_it_params = params.rbegin();
      auto r_it_anf_params = anf_params_without_monad.rbegin();
      for (size_t i = 0; i < case_call_input_size_; i++) {
        *r_it_params = *r_it_anf_params;
        r_it_params++;
        r_it_anf_params++;
      }
    }

    int index = 0;
    for (auto &it : params) {
      // auto name = std::static_pointer_cast<Parameter>(it)->name();
      auto name = it->ToString();
      //  the parameters which has not been converted to var
      if (vars_.find(name) == vars_.end()) {
        auto op = Convert(it);
        MS_LOG(WARNING) << "param name " << it->ToString();
        MS_EXCEPTION_IF_NULL(op);
        MS_LOG(INFO) << "add not var input " << it->ToString() << ", index " << index;
        if (op == nullptr) {
          MS_LOG(ERROR) << "Convert graph failed!";
          return false;
        }
        UpdateDataOpDesc(it, op);

        MS_LOG(INFO) << "add input " << it->ToString() << ", index " << index;
        (void)std::static_pointer_cast<Data>(op)->set_attr_index(index++);
        inputs.push_back(*op);
      } else if (vars_[name] != nullptr) {
        MS_LOG(INFO) << "add var input " << it->ToString();
        auto op = Convert(it);
        MS_EXCEPTION_IF_NULL(op);
        inputs.push_back(*op);
      }
    }
  }
  return true;
}

DfGraphConvertor &DfGraphConvertor::BuildGraph() {
  SetupDatasetIterGetNextNode(dataset_iter_getnext_);

  if (error_ != 0) {
    return *this;
  }

  // Case node set input.
  std::vector<AnfNodePtr> nodes = GetOrderedCNodes(anf_graph_);
  for (auto &it : nodes) {
    if (it->isa<CNode>() && IsCaseNode(it->cast<CNodePtr>())) {
      auto node = it->cast<CNodePtr>();
      auto input_node = node->input(0)->cast<CNodePtr>();
      GetCaseNodeInput(node, input_node);
    }
    if (it->isa<CNode>() && IsWhileNode(it->cast<CNodePtr>())) {
      auto node = it->cast<CNodePtr>();
      CacheWhileGraph(node);
      GetCallNodeInputs(node);
      auto while_graph = while_graph_cache_[node];
      SetParamIndexMap(while_graph);
      after_call_index_to_tuple_ = GetCallIndexTuple(GraphType::after);
    }
  }

  // update tuple_out_handle_cache_
  UpdateTupleOutCache();

  // set up dependencies
  MS_LOG(DEBUG) << "set up dependencies";
  nodes = GetOrderedCNodes(anf_graph_);
  for (auto &it : nodes) {
    SetNodeInput(it);
    SetOpControlInput(it);
    SetSubgraph(it);
    UpdateOpDesc(it);
  }

  if (cur_while_node_) {
    // convert after graph
    MS_LOG(INFO) << "convert while after begin...";
    auto while_graph = while_graph_cache_[cur_while_node_];
    auto after_graph_node = while_graph[2];
    ConvertWhileAfter(after_graph_node);
    MS_LOG(INFO) << "convert while after end...";
  }

  if (error_ == 0) {
    df_graph_ = make_shared<DfGraph>(anf_graph_->ToString());
  } else {
    return *this;
  }

  // set graph input according to the order from anf graph
  std::vector<Operator> inputs;
  if (!SetGraphInputs(inputs)) {
    return *this;
  }

  MS_LOG(DEBUG) << "trace output";
  if (cur_while_node_ == nullptr) {
    MS_LOG(DEBUG) << "cur_while_node_  is nullptr.";
    graph_outputs_.clear();
    TraceOutput(anf_graph_->get_return()->input(1));
  }

  // Add const nodes as graph input for some operator work with constant
  MS_LOG(INFO) << "graph const input size: " << graph_const_inputs_.size();
  std::transform(graph_const_inputs_.begin(), graph_const_inputs_.end(), std::back_inserter(inputs),
                 [](OperatorPtr x) { return *x; });

  MS_LOG(INFO) << "set graph input num: " << inputs.size();
  (void)df_graph_->SetInputs(inputs);

  // set graph output
  // set the value of finale return apply node as the output of dataflow graph
  MS_LOG(DEBUG) << "set output";
  MS_LOG(INFO) << "set graph output num: " << graph_outputs_.size();
  (void)df_graph_->SetOutputs(graph_outputs_);

  compute_sout_ << "}" << endl;
  // For the graph(e.g. eval_subgraph) whose IterNum is 1, donot set NeedIteration flag.
  if (ConfigManager::GetInstance().iter_num() > 1) {
    df_graph_->SetNeedIteration(true);
  }
  return *this;
}

void DfGraphConvertor::UpdateDataOpDesc(const AnfNodePtr &it, const OperatorPtr &op) const {
  auto node = std::static_pointer_cast<AnfNode>(it);
  if (node == nullptr) {
    MS_LOG(ERROR) << "Update data op descriptor failed! Invalid node.";
    return;
  }
  auto normal_shape_ptr = dyn_cast<abstract::Shape>(node->Shape());
  std::vector<int64_t> shape;
  if (normal_shape_ptr == nullptr) {
    MS_LOG(INFO) << "Invalid shape to update data op descriptor.";
    return;
  }
  shape = normal_shape_ptr->shape();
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

DfGraphPtr DfGraphConvertor::GetComputeGraph() { return df_graph_; }

DfGraphPtr DfGraphConvertor::GetInitGraph() { return init_graph_; }

DfGraphPtr DfGraphConvertor::GetSaveCheckpointGraph() { return save_ckp_graph_; }

DfGraphPtr DfGraphConvertor::GetBroadcastGraph() { return broadcast_graph_; }

bool DfGraphConvertor::IsSourceEdgeNode(const AnfNodePtr &node) {
  if (!node->isa<CNode>()) {
    return false;
  }
  auto cnode = node->cast<CNodePtr>();
  if (!IsCustomCNode(cnode)) {
    std::string name = GetCNodeTargetFuncName(cnode);
    if (name.empty()) {
      return false;
    }

    // Ignore apply node Depend, UpdateState, make_tuple. make_tuple in ge pipeline.
    if ((name == prim::kPrimDepend->name()) || (name == prim::kPrimUpdateState->name()) ||
        (name == prim::kPrimReturn->name()) || (name == prim::kPrimMakeTuple->name())) {
      return false;
    }
  }
  // Load and other normal primitives which contain monad node.
  auto has_monad = std::any_of(cnode->inputs().begin(), cnode->inputs().end(),
                               [](const AnfNodePtr &node) -> bool { return HasAbstractMonad(node); });
  if (has_monad) {
    return true;
  }

  // primitive with make_tuple as input
  for (auto &input : cnode->inputs()) {
    if (IsPrimitiveCNode(input, prim::kPrimMakeTuple)) {
      auto tuple = input->cast<CNodePtr>();
      auto ret = std::any_of(tuple->inputs().begin(), tuple->inputs().end(),
                             [](const AnfNodePtr &node) -> bool { return HasAbstractMonad(node); });
      if (ret) {
        return true;
      }
    }
  }

  return false;
}

bool DfGraphConvertor::IsControlEdgeNode(const AnfNodePtr &node) {
  if (!node->isa<CNode>()) {
    return false;
  }
  auto cnode = node->cast<CNodePtr>();
  if (!IsCustomCNode(cnode)) {
    std::string name = GetCNodeTargetFuncName(cnode);
    if (name.empty()) {
      return false;
    }

    // Ignore apply node of Load, Depend, UpdateState, make_tuple, return
    if ((name == prim::kPrimLoad->name()) || (name == prim::kPrimDepend->name()) ||
        (name == prim::kPrimUpdateState->name()) || (name == prim::kPrimMakeTuple->name()) ||
        (name == prim::kPrimReturn->name())) {
      return false;
    }
  }
  return true;
}

OperatorPtr DfGraphConvertor::ToOperatorPtr(const AnfNodePtr &node) {
  auto op = Convert(GetRealOpNode(node));
  if (op == nullptr) {
    MS_LOG(ERROR) << "Convert real op node to operator failed, " << node->ToString();
    error_ = FAILED;
    return nullptr;
  }
  return op;
}

void DfGraphConvertor::AddEdgeToCache(const AnfNodePtr &src, const AnfNodePtr &dest) {
  auto item = monad_control_edge_cache_.find(src);
  if (item == monad_control_edge_cache_.end()) {
    monad_control_edge_cache_[src] = std::set<AnfNodePtr>{dest};
  } else {
    item->second.insert(dest);
  }
}

void DfGraphConvertor::AddEdgeForLoad(const AnfNodePtr &node) {
  auto func_graph = node->func_graph();
  MS_EXCEPTION_IF_NULL(func_graph);
  auto mng = func_graph->manager();
  if (mng == nullptr) {
    mng = Manage(func_graph, true);
    func_graph->set_manager(mng);
  }
  auto manager = func_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  if (manager->node_users().find(node) == manager->node_users().end()) {
    MS_LOG(EXCEPTION) << "Can't find node in nodes_users.";
  }
  auto &users = manager->node_users()[node];
  std::shared_ptr<std::vector<AnfNodePtr>> src_node_list = std::make_shared<std::vector<AnfNodePtr>>();
  std::shared_ptr<std::vector<AnfNodePtr>> dst_node_list = std::make_shared<std::vector<AnfNodePtr>>();
  for (const auto &iter : users) {
    auto user_node = iter.first;
    auto name = GetCNodeTargetFuncName(user_node->cast<CNodePtr>());
    if (name == prim::kPrimUpdateState->name()) {
      FindDestOps(user_node, dst_node_list, false);
      continue;
    }
    if (IsControlEdgeNode(user_node)) {
      src_node_list->push_back(user_node);
      continue;
    }
    FindDestOps(user_node, src_node_list, false);
  }

  // add to cache
  for (auto &dest : *dst_node_list) {
    for (auto &src : *src_node_list) {
      AddEdgeToCache(src, dest);
    }
  }
}

void DfGraphConvertor::FindDestOps(const AnfNodePtr &node, const std::shared_ptr<std::vector<AnfNodePtr>> &node_list,
                                   bool top) {
  MS_EXCEPTION_IF_NULL(node);
  auto func_graph = node->func_graph();
  MS_EXCEPTION_IF_NULL(func_graph);
  auto mng = func_graph->manager();
  if (mng == nullptr) {
    mng = Manage(func_graph, true);
    func_graph->set_manager(mng);
  }
  auto manager = func_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);

  auto users = manager->node_users()[node];
  for (const auto &iter : users) {
    auto user_node = iter.first;
    if (IsSubGraph() && user_node == call_node_in_while_body_) {
      continue;
    }
    if (IsControlEdgeNode(user_node)) {
      if (!top) {
        node_list->push_back(user_node);
      }
    } else {
      FindDestOps(user_node, node_list, false);
    }
  }
}

void DfGraphConvertor::AutoMonadCollectInput(const AnfNodePtr &node) {
  if (!IsSourceEdgeNode(node)) {
    return;
  }

  // Add control edge if contain monad input.
  std::string name = GetCNodeTargetFuncName(node->cast<CNodePtr>());
  if (name == prim::kPrimLoad->name()) {
    AddEdgeForLoad(node);
  } else {
    auto src_ops = ToOperatorPtr(node);
    if (src_ops != nullptr) {
      // Find dest ops list
      std::shared_ptr<std::vector<AnfNodePtr>> dst_node_list = std::make_shared<std::vector<AnfNodePtr>>();
      FindDestOps(node, dst_node_list, true);
      for (auto &dest : *dst_node_list) {
        AddEdgeToCache(node, dest);
      }
    }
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
      (void)dest_ops->AddControlInput(*src_ops);
#ifdef DRAW_GE_GRAPH
      compute_sout_ << op_draw_name_[node.get()] << " -> " << op_draw_name_[dest.get()] << "[style=\"dotted\"]" << endl;
#endif
    }
  }
}

void DfGraphConvertor::AutoMonadSetControlInput(const AnfNodePtr &node) {
  AutoMonadCollectInput(node);
  AutoMonadSetInput(node);
}

void DfGraphConvertor::SetOpControlInput(const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  AutoMonadSetControlInput(node);
  if (control_edge_cache_.find(node.get()) == control_edge_cache_.end()) {
    return;
  }

  std::vector<ControlEdge> control_edges = control_edge_cache_[node.get()];
  if ((control_edges.empty())) {
    MS_LOG(ERROR) << "Get control edge node's src or dest operator failed";
    return;
  }

  for (auto &item : control_edges) {
    (void)item.dest_op->AddControlInput(*item.src_op);
  }
}

const std::vector<std::string> trans_var_list = {string(kNameAssign), string(kNameAssignAdd), string(kNameAssignSub)};

AnfNodePtr DfGraphConvertor::ParseLoadInput(const CNodePtr &cnode) {
  if (cnode->inputs().size() < 3) {
    MS_LOG(EXCEPTION) << "input size error, " << cnode->ToString();
  }
  const size_t para_index = 1;
  return cnode->input(para_index);
}

void DfGraphConvertor::SetTupleOpInput(const OpAdapterPtr &adpt, const CNodePtr &node, const AnfNodePtr &pred,
                                       const OperatorPtr &src, int index) {
  std::shared_ptr<std::vector<OutHandler>> handler_vec = tuple_out_handle_cache_[pred.get()];
  std::shared_ptr<std::vector<OutHandler>> handler_vec_without_monad = std::make_shared<std::vector<OutHandler>>();
  bool with_monad = false;
  for (auto &handler : *handler_vec) {
    // when tuple with monad type element, the handler operator is nullptr, should be ignored.
    if (handler.op == nullptr) {
      if ((handler.node != nullptr) && !HasAbstractMonad(handler.node)) {
        MS_LOG(WARNING) << "Unsupported node in tuple : " << node->ToString();
      }
      continue;
    }
    with_monad = true;
    handler_vec_without_monad->push_back(handler);
  }
  int ret = adpt->setInput(src, index, handler_vec_without_monad);
  if ((ret == 0) && pred->isa<CNode>() && (pred->cast<CNodePtr>()->inputs().size() == handler_vec->size() + 1)) {
    for (unsigned int j = 0; j < handler_vec_without_monad->size(); j++) {
      AnfNodePtr input_node = pred->cast<CNodePtr>()->input(j + 1);
      if (with_monad) {
        input_node = handler_vec_without_monad->at(j).node;
      }
      compute_sout_ << op_draw_name_[input_node.get()] << " -> " << op_draw_name_[node.get()] << ":" << index << endl;
      AddGraphConstInput(handler_vec_without_monad->at(j).op);
    }
    return;
  }
  MS_LOG(WARNING) << "This anf node is not supported as a tuple item : " << node->ToString();
}

AnfNodePtr DfGraphConvertor::TransformConstOp(const CNodePtr &node, AnfNodePtr pred) {
  // transform "Const" op to "Variable" op when the next node is "Assign" op.
  std::string c_name = GetCNodeTargetFuncName(node);
  auto pos = std::find(trans_var_list.begin(), trans_var_list.end(), c_name);
  if (!training_ && !IsSubGraph() && pos != trans_var_list.end() && pred->isa<Parameter>()) {
    std::string name = std::static_pointer_cast<Parameter>(pred)->name();
    auto op_itor = op_cache_.find(pred.get());
    if (op_itor == op_cache_.end()) {
      MS_LOG(EXCEPTION) << "Can not find op for node " << pred->ToString() << ".";
      return nullptr;
    }
    if (op_itor->second != nullptr &&
        (op_itor->second->GetOpType() == "Constant" || op_itor->second->GetOpType() == "Const") &&
        vars_.find(name) != vars_.end()) {
      auto variable = std::make_shared<Variable>(name);
      auto desc = vars_[name]->GetOutputDesc("y");
      (void)variable->update_output_desc_y(desc);
      MS_LOG(DEBUG) << "Trans to variable, var = " << variable->GetName() << ".";
      op_itor->second = variable;  // replace parameter with variable
      vars_[name] = variable;
    }
  }
  return pred;
}

AnfNodePtr DfGraphConvertor::GetRealInputNode(const CNodePtr &node, const AnfNodePtr &input) {
  if (input == nullptr || node == nullptr) {
    return nullptr;
  }
  AnfNodePtr pred = input;
  while (pred->isa<CNode>() && GetCNodeTargetFuncName(pred->cast<CNodePtr>()) == prim::kPrimDepend->name()) {
    pred = pred->cast<CNodePtr>()->input(1);
  }

  // skip input of UMonad, IOMonad
  if (IsValueNode<UMonad>(pred) || IsValueNode<IOMonad>(pred)) {
    return nullptr;
  }
  if (HasAbstractMonad(pred)) {
    return nullptr;
  }

  // skip input of the None, UpdateState
  if (IsValueNode<None>(pred) || IsPrimitiveCNode(pred, prim::kPrimUpdateState)) {
    return nullptr;
  }

  if (IsPrimitiveCNode(pred, prim::kPrimLoad)) {
    pred = ParseLoadInput(pred->cast<CNodePtr>());
  }

  return TransformConstOp(node, pred);
}

std::vector<AnfNodePtr> DfGraphConvertor::GetGraphParamsWithoutMonad(const std::vector<AnfNodePtr> &params) {
  std::vector<AnfNodePtr> res;
  for (auto &i : params) {
    if (HasAbstractUMonad(i) || HasAbstractIOMonad(i)) {
      continue;
    }
    res.push_back(i);
  }
  return res;
}

void DfGraphConvertor::SetOpNormalInput(const OpAdapterPtr &adpt, const CNodePtr &node,
                                        const std::vector<AnfNodePtr> &inputs, AnfNodePtr pred, size_t i) {
  OperatorPtr op = nullptr;
  bool is_pred_handler = false;
  OutHandler out_handler;
  OperatorPtr src = Convert(node);
  int index = SizeToInt(i);
  if (IsSubGraph() && pred->isa<Parameter>()) {
    auto iter = std::find(inputs_.begin(), inputs_.end(), pred);
    if (iter != inputs_.end()) {
      auto idx = iter - inputs_.begin();
      size_t app_size = 0;
      for (auto cit_it = call_index_to_tuple_.begin(); cit_it != call_index_to_tuple_.end(); cit_it++) {
        auto tuple_idx = cit_it->first;
        if (tuple_idx < static_cast<size_t>(idx)) {
          app_size += cit_it->second->first.size() - 1;
        } else {
          break;
        }
      }
      MS_LOG(INFO) << "while sub graph: link op: " << pred->ToString()
                   << "'s index in graph: " << anf_graph_->ToString() << " from original  " << idx << " to new "
                   << idx + app_size << " because of tuple node";
      op = while_subgraph_input_ph_.at(idx + app_size);
    } else {
      op = Convert(pred);
    }
  } else if (IsAfterGraph() && pred->isa<Parameter>()) {
    auto iter = std::find(inputs_.begin(), inputs_.end(), pred);
    auto node_without_monad = GetGraphParamsWithoutMonad(anf_graph_->parameters());
    auto it_dy = std::find(node_without_monad.begin(), node_without_monad.end(), pred);
    MS_LOG(INFO) << "nodes without monad and dynamic shape size: " << inputs_.size()
                 << " in graph: " << anf_graph_->ToString();
    MS_LOG(INFO) << "nodes without monad size: " << node_without_monad.size()
                 << " in graph: " << anf_graph_->ToString();
    if (iter != inputs_.end()) {
      is_pred_handler = true;
      auto idx = prev_after_cond_map_[iter - inputs_.begin()];
      size_t app_size = 0;
      for (auto &pce_it : prev_cond_to_ex_) {
        auto prev_idx = pce_it.first;
        if (prev_idx < idx) {
          app_size += pce_it.second.size() - 1;
        } else {
          break;
        }
      }

      MS_LOG(INFO) << "while after graph: link op: " << pred->ToString()
                   << "'s index in graph: " << anf_graph_->ToString() << " from original  " << idx << " to new "
                   << idx + app_size << " because of tuple node";
      out_handler = while_output_handle_cache_[prev_while_node_]->at(idx + app_size);
      MS_LOG(INFO) << "while after graph : Link while op " << out_handler.op->GetName() << " to " << src->GetName();
      // to add while node to src
      // compute_sout_ << op_draw_name_[cur_while_node.get()] << " -> " << op_draw_name_[node.get()] << ":" << i <<
      // endl;
    } else if (it_dy != node_without_monad.end()) {
      is_pred_handler = true;
      auto idx = it_dy - node_without_monad.begin();
      auto main_idx = dynamic_shape_node_prev_idx_cache_[idx];
      MS_LOG(INFO) << "while after graph : idx  " << idx << " to main_idx " << main_idx;
      out_handler = dynamic_shape_prev_handle_cache_[main_idx];
      MS_LOG(INFO) << "while after graph : Link while op " << out_handler.op->GetName() << " to " << src->GetName();
    } else {
      op = Convert(pred);
      MS_LOG(INFO) << "while after graph : Link op ." << op->GetName() << " to " << src->GetName();
    }
  } else {
    op = Convert(pred);
  }
  int ret = is_pred_handler ? adpt->setInput(src, index, out_handler) : adpt->setInput(src, index, op);
  if (ret == 0 && !is_pred_handler) {
    compute_sout_ << op_draw_name_[pred.get()] << " -> " << op_draw_name_[node.get()] << ":" << i << endl;
    AddGraphConstInput(op);
  }
}

void DfGraphConvertor::SetOpInput(const OpAdapterPtr &adpt, const CNodePtr &node) {
  OperatorPtr src = Convert(node);
  int case_flag = 0;
  auto &inputs = node->inputs();
  size_t input_size = inputs.size();
  if (!IsSubGraph() && call_input_handle_cache_.find(node) != call_input_handle_cache_.end()) {
    // set inputs for call_node(while...)
    auto &handles = call_input_handle_cache_[node];
    MS_LOG(INFO) << "call node input size: " << handles->size();
    adpt->setInput(src, 1, handles);
    return;
  }
  if (case_input_handle_cache_.find(node.get()) != case_input_handle_cache_.end()) {
    case_flag = 1;
    input_size = case_input_handle_cache_[node.get()]->size() + 1;
    MS_LOG(INFO) << "case: " << node->ToString() << "'s input size: " << input_size;
  }
  MS_LOG(INFO) << "op:  " << src->GetName() << "'s input size is " << input_size - 1;

  for (size_t i = 1; i < input_size; i++) {
    AnfNodePtr pred = nullptr;
    if (case_flag != 0) {
      pred = case_input_handle_cache_[node.get()]->at(i - 1);
    } else {
      pred = inputs[i];
    }
    pred = GetRealInputNode(node, pred);
    if (pred == nullptr) {
      continue;
    }
    if (HasAbstractMonad(pred)) {
      continue;
    }

    int index = SizeToInt(i);
    // find in out_hadnle_cache_ first
    auto it = out_handle_cache_.find(pred.get());
    if (it != out_handle_cache_.end()) {
      int ret = adpt->setInput(src, index, it->second);
      if (ret == 0) {
        if (pred->isa<CNode>() && GetCNodeTargetFuncName(pred->cast<CNodePtr>()) == prim::kTupleGetItem) {
          compute_sout_ << op_draw_name_[pred->cast<CNodePtr>()->input(1).get()] << " -> " << op_draw_name_[node.get()]
                        << ":" << i << endl;
        } else if (pred->isa<Parameter>()) {
          compute_sout_ << op_draw_name_[pred.get()] << " -> " << op_draw_name_[node.get()] << ":" << i << endl;
        } else {
          // don't draw anything.
          MS_LOG(INFO) << "DRAW_GE_GRAPH: Shouldn't have this case.";
        }
        AddGraphConstInput(it->second.op);
      }
    } else if (tuple_out_handle_cache_.find(pred.get()) != tuple_out_handle_cache_.end()) {
      SetTupleOpInput(adpt, node, pred, src, index);
    } else {
      SetOpNormalInput(adpt, node, inputs, pred, i);
    }
  }
}

void DfGraphConvertor::AddGraphConstInput(const OperatorPtr &op) {
  if (IsSubGraph()) {
    return;
  }

  if (op->GetOpType() == "Constant" || op->GetOpType() == "Const") {
    graph_const_inputs_.push_back(op);
  }
}

void DfGraphConvertor::SetNodeInput(const AnfNodePtr node) {
  if (!node->isa<CNode>()) {
    return;
  }
  if (op_cache_.find(node.get()) == op_cache_.end()) {
    return;
  }
  auto cnode = node->cast<CNodePtr>();
  OpAdapterPtr adpt = FindAdapter(cnode, training_);
  if (adpt == nullptr) {
    error_ = NOT_FOUND;
    return;
  }

  // get Operator from op_cache_, use adapter to set Inputs
  DfGraphConvertor::SetOpInput(adpt, cnode);
}

void DfGraphConvertor::ProcessSubgraph(AnfNodePtr node, const std::vector<AnfNodePtr> &inputs) {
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
  converter.case_call_input_size_ = case_call_input_size_;
  (void)converter.ConvertAllNode().BuildGraph();
  std::string name = graph_node->ToString() + "_ge_graph.dot";
  if (MsContext::GetInstance()->get_param<bool>(MS_CTX_SAVE_GRAPHS_FLAG)) {
    converter.DrawComputeGraph(name);
  }
  branches_map_[node.get()] = *(converter.df_graph_);
}

// Update GE op's shape and type info
void DfGraphConvertor::UpdateOpDesc(const AnfNodePtr node) {
  if (node == nullptr || !node->isa<CNode>()) {
    return;
  }

  if (op_cache_.find(node.get()) == op_cache_.end()) {
    return;
  }

  OpAdapterPtr adpt = FindAdapter(node, training_);
  if (adpt == nullptr) {
    error_ = NOT_FOUND;
    return;
  }

  // get Operator from op_cache_
  OperatorPtr op = Convert(node);

  if (call_input_handle_cache_.find(node) == call_input_handle_cache_.end()) {
    adpt->updateOutputDesc(op, node->Shape(), node->Type(), node);
  } else {
    auto in_handle = call_input_handle_cache_[node];
    std::vector<abstract::BaseShapePtr> shape_vec;
    std::vector<TypePtr> type_vec;
    //  std::vector<std::string> format_vec;
    for (size_t i = 0; i < in_handle->size(); i++) {
      auto node = in_handle->at(i).node;
      shape_vec.push_back(node->Shape());
      type_vec.push_back(node->Type());
      //   format_vec.push_back(GetOpIOFormat(node));
    }
    auto tuple_shape = std::make_shared<abstract::TupleShape>(shape_vec);
    auto tuple_type = std::make_shared<Tuple>(type_vec);

    adpt->updateOutputDesc(op, tuple_shape, tuple_type, GetOpIOFormat(node));
  }
}

size_t DfGraphConvertor::GetTupleInputSize(const CNodePtr tuple) {
  size_t ret = 0;
  for (size_t i = 1; i < tuple->inputs().size(); i++) {
    auto j = tuple->input(i);
    if (HasAbstractUMonad(j) || HasAbstractIOMonad(j) || IsDynamicShapeNode(j)) {
      continue;
    }
    if (j->isa<CNode>()) {
      auto branch_node = j->cast<CNodePtr>();
      ret += branch_node->inputs().size() - INPUT_OFFSET;
    } else {
      ret++;
    }
  }
  MS_LOG(INFO) << "get tuple node: " << tuple->ToString() << "'s input size: " << ret;
  return ret;
}

size_t DfGraphConvertor::GetCallNodeInputSize() {
  if (cur_while_node_ == nullptr || !cur_while_node_->isa<CNode>()) {
    return 0;
  }
  auto cnode = cur_while_node_->cast<CNodePtr>();
  auto in = cnode->input(0)->cast<CNodePtr>();
  std::vector<AnfNodePtr> inputs(in->inputs().begin() + INPUT_OFFSET, in->inputs().end());
  std::copy(cnode->inputs().begin() + 1, cnode->inputs().end(), std::back_inserter(inputs));
  size_t ret = 0;
  for (size_t i = 0; i < inputs.size(); i++) {
    auto j = inputs[i];
    if (HasAbstractUMonad(j) || HasAbstractIOMonad(j) || IsDynamicShapeNode(j)) {
      continue;
    }
    if (IsAfterGraph() && j->isa<Parameter>()) {
      auto idx = std::find(inputs_.begin(), inputs_.end(), j) - inputs_.begin();
      if (call_index_to_tuple_.find(idx) != call_index_to_tuple_.end()) {
        ret += call_index_to_tuple_[idx]->first.size();
      } else {
        ret++;
      }
    } else if (j->isa<CNode>() && GetCNodeTargetFuncName(j->cast<CNodePtr>()) == prim::kPrimMakeTuple->name()) {
      ret += GetTupleInputSize(j->cast<CNodePtr>());
    } else {
      ret++;
    }
  }
  MS_LOG(INFO) << "get call node: " << cnode->ToString() << "'s input size: " << ret;
  return ret;
}

OperatorPtr DfGraphConvertor::Convert(const AnfNodePtr node) {
  if (node == nullptr) {
    MS_LOG(ERROR) << "node is nullptr";
    error_ = NOT_FOUND;
    return nullptr;
  }
  // find in cache
  if (op_cache_.count(node.get())) {
    return op_cache_[node.get()];
  }
  if (IsSubGraph()) {
    node->set_is_subgraph_node(true);
  }

  // do not convert primitive node, Load, UpdateState
  if (IsValueNode<Primitive>(node) || IsPrimitiveCNode(node, prim::kPrimLoad) ||
      IsPrimitiveCNode(node, prim::kPrimUpdateState)) {
    return nullptr;
  }
  // convert a new one
  if (node->isa<CNode>()) {
    auto cnode = node->cast<CNodePtr>();
    if (IsSubGraph() && IsWhileNode(cnode)) {
      return nullptr;
    }
    if (!IsSubGraph() && IsWhileNode(cnode)) {
      cur_while_node_ = node;
      cur_while_node_out_size_ = GetCallNodeInputSize();
    }
    return ConvertCNode(cnode);
  }

  if (node->isa<Parameter>() && IsSubGraph()) {
    return nullptr;
  }

  if (node->isa<Parameter>()) {
    return ConvertParameter(node);
  }
  if (node->isa<ValueNode>()) {
    if (IsValueNode<Monad>(node)) {
      return nullptr;
    }
    return ConvertValueNode(node->cast<ValueNodePtr>());
  }

  MS_LOG(ERROR) << "Invalid AnfNode";
  error_ = INVALID_ARGUMENT;
  return nullptr;
}

void DfGraphConvertor::ConvertMakeTuple(const CNodePtr node) {
  std::shared_ptr<std::vector<OutHandler>> tuple_items = std::make_shared<std::vector<OutHandler>>();
  // convert each tuple item to a OutHandler
  for (size_t i = 1; i < node->inputs().size(); i++) {
    AnfNodePtr item = node->input(i);
    if (IsPrimitiveCNode(item, prim::kPrimLoad)) {
      item = ParseLoadInput(item->cast<CNodePtr>());
    }
    OperatorPtr op = nullptr;
    if (!IsNormalGraph() && item->isa<Parameter>()) {
      auto iter = std::find(inputs_.begin(), inputs_.end(), item);
      auto node_without_monad = GetGraphParamsWithoutMonad(anf_graph_->parameters());
      auto it_dy = std::find(node_without_monad.begin(), node_without_monad.end(), item);
      if (iter != inputs_.end()) {
        auto ex = prev_cond_to_ex_[prev_after_cond_map_[iter - inputs_.begin()]];
        auto handle = while_output_handle_cache_[prev_while_node_]->at(ex[0]);
        op = handle.op;
      } else if (it_dy != node_without_monad.end()) {
        auto idx = it_dy - node_without_monad.begin();
        auto main_idx = dynamic_shape_node_prev_idx_cache_[idx];
        auto handle = dynamic_shape_prev_handle_cache_[main_idx];
        op = handle.op;
      } else {
        // common parameter case
        op = Convert(item);
      }
    } else {
      op = Convert(item);
    }
    if (op != nullptr) {
      tuple_items->emplace_back(OutHandler(op, "", item));
    } else if (out_handle_cache_.find(item.get()) != out_handle_cache_.end()) {
      tuple_items->push_back(out_handle_cache_[item.get()]);
    } else {
      tuple_items->push_back(OutHandler(nullptr, "", item));
    }
  }

  MS_LOG(DEBUG) << "ConvertMakeTuple: " << node.get() << " " << tuple_items->size();
  tuple_out_handle_cache_[node.get()] = tuple_items;
  return;
}

void DfGraphConvertor::ConvertTopK(const CNodePtr node) {
  MS_EXCEPTION_IF_NULL(node);
  MS_LOG(INFO) << "Convert TopK second input's type from int64 to int32.";
  auto value_ptr = node->input(2)->cast<ValueNodePtr>();
  MS_EXCEPTION_IF_NULL(value_ptr);
  std::ostringstream ss;
  ss << "op" << value_ptr.get();
  op_draw_name_[value_ptr.get()] = ss.str();
  compute_sout_ << ss.str() << "[label= \"" << value_ptr->value()->ToString() << "\" shape=ellipse]" << endl;
  auto input_value = value_ptr->value();
  auto int64_value = GetValue<int64_t>(input_value);
  OpAdapterPtr adpt = FindAdapter(value_ptr, training_);
  auto op = adpt->generate(value_ptr);
  adpt->setAttr(op, "value", static_cast<int32_t>(int64_value));
  op_cache_[value_ptr.get()] = op;
}

std::vector<int64_t> DfGraphConvertor::CastToInt(const ValuePtr &value) {
  if (value == nullptr) {
    MS_LOG(WARNING) << "Value ptr is nullptr.";
    return {};
  }
  std::vector<int64_t> cur_value = {};
  if (utils::isa<ValueSequencePtr>(value)) {
    auto val_seq_ptr = value->cast<ValueSequencePtr>();
    MS_EXCEPTION_IF_NULL(val_seq_ptr);
    if (!val_seq_ptr->value().empty()) {
      auto first_val = val_seq_ptr->value().front();
      MS_EXCEPTION_IF_NULL(first_val);
      MS_EXCEPTION_IF_NULL(first_val->type());
      if (first_val->type()->number_type() == kNumberTypeInt64) {
        cur_value = GetValue<std::vector<int64_t>>(value);
      } else {
        auto origin_value = GetValue<std::vector<int>>(value);
        (void)std::transform(origin_value.begin(), origin_value.end(), std::back_inserter(cur_value),
                             [](int index) { return static_cast<int64_t>(index); });
      }
    }
  } else {
    MS_EXCEPTION_IF_NULL(value->type());
    if (value->type()->number_type() == kNumberTypeInt64) {
      cur_value.push_back(GetValue<int64_t>(value));
    } else {
      cur_value.push_back(static_cast<int64_t>(GetValue<int>(value)));
    }
  }
  return cur_value;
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
  auto op = adpt->generate(node);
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

  (void)op->SetAttr("shape", list);
  op_cache_[node.get()] = op;
}

AnfNodePtr DfGraphConvertor::TraceTupleGetItem(const CNodePtr &node, uint64_t *index) {
  const int TUPLE_GET_ITEM_INDEX = 2;
  if (node->inputs().size() < 3) {  // "tuple_getitem" primitive must have 3 inputs
    MS_LOG(EXCEPTION) << "length of inputs of TupleGetItem is less than 3";
  }
  auto index_node = node->inputs()[TUPLE_GET_ITEM_INDEX];
  if (!index_node->isa<ValueNode>()) {
    error_ = INVALID_ARGUMENT;
    MS_LOG(EXCEPTION) << "can't convert get item with non-constant index";
  }
  *index = LongToUlong(GetValue<int64_t>(GetValueNode(index_node)));
  return node->inputs()[1];
}

AnfNodePtr DfGraphConvertor::TraceDepend(const CNodePtr &node) {
  auto cnode = node->cast<CNodePtr>();
  if (cnode->inputs().size() < 3) {  // "Depend" primitive have 3 inputs
    MS_LOG(EXCEPTION) << "length of inputs of depend is less than 3";
  }
  return cnode->inputs()[1];
}

AnfNodePtr DfGraphConvertor::TraceMakeTuple(const CNodePtr &node, uint64_t index) {
  if (index + 1 >= node->inputs().size()) {
    MS_LOG(EXCEPTION) << "length of make_tuple is less than index: " << index;
  }
  return node->inputs()[index + 1];
}

OutHandler DfGraphConvertor::GetHandler(const AnfNodePtr &node) {
  if (node == nullptr) {
    MS_LOG(ERROR) << "Get nullptr while getting handler from node";
    return OutHandler(nullptr, "");
  }
  auto op = Convert(node);
  if (op != nullptr) {
    auto name = op->GetName();
    if (vars_.count(name) && vars_[name] != nullptr) {
      op = vars_[name];
      MS_LOG(INFO) << "update tuple_out_handle_cache_ " << name;
    }
    return OutHandler(op, "", node);
  } else if (out_handle_cache_.find(node.get()) != out_handle_cache_.end()) {
    return out_handle_cache_[node.get()];
  } else {
    MS_LOG(DEBUG) << "Add an empty out handler: " << node->ToString();
    return OutHandler();
  }
}

OutHandler DfGraphConvertor::GetHandler(const AnfNodePtr &node, const std::stack<uint64_t> &index_stack,
                                        AnfNode *const draw_index) {
  if (node == nullptr) {
    MS_LOG(ERROR) << "Get nullptr while trace real op";
    return OutHandler(nullptr, "");
  }
  std::ostringstream ss;
  ss << "op" << node.get();
  if (index_stack.empty()) {
    op_draw_name_[draw_index] = ss.str();
    return OutHandler(Convert(node), "");
  } else {
    OpAdapterPtr adpt = FindAdapter(node, training_);
    if (adpt == nullptr) {
      MS_LOG(ERROR) << "Can not get node output as adpt is nullptr!";
      error_ = NOT_FOUND;
      return OutHandler(nullptr, "");
    }
    OperatorPtr op = Convert(node);
    if (op == nullptr) {
      error_ = NOT_FOUND;
      MS_LOG(ERROR) << "Can not convert node for trace real op";
      return OutHandler(nullptr, "");
    }
    op_draw_name_[draw_index] = ss.str();
    return adpt->getOutput(Convert(node), UintToInt(index_stack.top()));
  }
}

// get the real operator through maketuple tuple_getitem depend
OutHandler DfGraphConvertor::TraceRealOp(AnfNodePtr node) {
  bool flag = IsPrimitiveCNode(node, prim::kPrimTupleGetItem) || IsPrimitiveCNode(node, prim::kPrimMakeTuple) ||
              IsPrimitiveCNode(node, prim::kPrimDepend);
  std::stack<uint64_t> index_stack;
  auto draw_index = node.get();
  while (flag) {
    flag = false;
    if (IsPrimitiveCNode(node, prim::kPrimTupleGetItem)) {
      uint64_t index;
      node = TraceTupleGetItem(node->cast<CNodePtr>(), &index);
      index_stack.push(index);
      flag = true;
    } else if (IsPrimitiveCNode(node, prim::kPrimMakeTuple)) {
      if (index_stack.empty()) {
        MS_LOG(ERROR) << "TraceRealOp find a make_tuple node";
        return OutHandler(nullptr, "");
      } else {
        node = TraceMakeTuple(node->cast<CNodePtr>(), index_stack.top());
        index_stack.pop();
        flag = true;
      }
    } else if (IsPrimitiveCNode(node, prim::kPrimDepend)) {
      node = TraceDepend(node->cast<CNodePtr>());
      flag = true;
    }
  }
  return GetHandler(node, index_stack, draw_index);
}

void DfGraphConvertor::ConvertTupleGetItem(const CNodePtr node) {
  auto handle = TraceRealOp(node);
  if (handle.op == nullptr) {
    MS_LOG(ERROR) << "Failed to trace tuple get item";
    return;
  }
  out_handle_cache_[node.get()] = handle;
}

// Get the real op for tuple_getitem through make tuple, or depend
AnfNodePtr DfGraphConvertor::GetRealOpNode(AnfNodePtr node) {
  const int TUPLE_GET_ITEM_INDEX = 2;
  if (IsPrimitiveCNode(node, prim::kPrimTupleGetItem)) {
    auto node_inputs = node->cast<CNodePtr>()->inputs();
    if (node_inputs.size() != 3) {  // "tuple_getitem" primitive must have 3 inputs
      MS_LOG(ERROR) << "tuple get item node not correct!";
      error_ = FAILED;
      return node;
    }
    MS_EXCEPTION_IF_NULL(node_inputs[TUPLE_GET_ITEM_INDEX]);
    if (!node_inputs[TUPLE_GET_ITEM_INDEX]->isa<ValueNode>()) {
      error_ = INVALID_ARGUMENT;
      MS_LOG(EXCEPTION) << "can't convert get item with non-constant index";
    }
    auto value_ptr = GetValueNode(node_inputs[TUPLE_GET_ITEM_INDEX])->cast<Int32ImmPtr>();
    if (value_ptr == nullptr) {
      MS_LOG(ERROR) << "Can not convert get item as value is nullptr!";
      error_ = FAILED;
      return node;
    }
    int64_t index = value_ptr->value();

    // make_tuple apply inputs:make_tuple, [tuple_items,]
    if (IsPrimitiveCNode(node_inputs[1], prim::kPrimMakeTuple)) {
      auto tuple_inputs = node->cast<CNodePtr>()->inputs();
      if (tuple_inputs.size() < LongToSize(index + 1L)) {
        MS_LOG(ERROR) << "make tuple input items node not correct! size:" << tuple_inputs.size()
                      << ", item index:" << index;
        error_ = FAILED;
        return node;
      }
      return GetRealOpNode(tuple_inputs[LongToSize(index + 1L)]);
    }
    return GetRealOpNode(node_inputs[1]);
  }

  // depend apply inputs: depend,output,depended_node
  if (IsPrimitiveCNode(node, prim::kPrimDepend)) {
    auto depend_inputs = node->cast<CNodePtr>()->inputs();
    if (depend_inputs.size() != 3) {  // "Depend" primitive have 3 inputs
      MS_LOG(ERROR) << "depend input items not correct";
      error_ = FAILED;
      return node;
    }
    return GetRealOpNode(depend_inputs[1]);
  }
  return node;
}

// convert the anf node to corresponding operator list
std::vector<OperatorPtr> DfGraphConvertor::ConvertDependNode(const AnfNodePtr node) {
  if (IsPrimitiveCNode(node, prim::kPrimMakeTuple)) {
    std::vector<OperatorPtr> op_lists;
    auto node_inputs = node->cast<CNodePtr>()->inputs();
    for (size_t index = 1; index < node_inputs.size(); index++) {
      auto op = Convert(GetRealOpNode(node_inputs[index]));
      if (op == nullptr) {
        MS_LOG(ERROR) << "Convert real op node to operator failed";
        error_ = FAILED;
        return std::vector<OperatorPtr>({});
      }
      op_lists.push_back(op);
    }
    return op_lists;
  }

  auto op = Convert(GetRealOpNode(node));
  if (op == nullptr) {
    MS_LOG(ERROR) << "Convert real op node to operator failed";
    error_ = FAILED;
    return std::vector<OperatorPtr>({});
  }
  return std::vector<OperatorPtr>({op});
}

bool DfGraphConvertor::CheckCNode(const std::string &name, const CNodePtr node) {
  // ignore apply node of return
  if (name == "" || name == prim::kPrimReturn->name() || name == prim::kPrimDepend->name() ||
      name == prim::kPrimSwitchLayer->name() || name == prim::kPrimPartial->name() ||
      name == prim::kPrimSwitch->name()) {
    return false;
  }

  // Convert TopK second input from int64 to int32.
  if (name == prim::kPrimTopK->name()) {
    ConvertTopK(node);
    return true;
  }

  // Convert Reshape add const input to attr(shape)
  if (name == prim::kPrimReshape->name()) {
    ConvertReshape(node);
    return true;
  }

  // make_tuple is used for a dynamic_input, convert it to a vector of OutHandlers
  if (name == prim::kPrimMakeTuple->name()) {
    ConvertMakeTuple(node);
    return false;
  }

  // As for nodes with multi outputs, convert tuple_getitem to OutHandle
  if (name == prim::kPrimTupleGetItem->name()) {
    ConvertTupleGetItem(node);
    return false;
  }

  return true;
}

OperatorPtr DfGraphConvertor::ConvertCNode(const CNodePtr node) {
  SaveParamFormat(node);
  std::string name = GetCNodeTargetFuncName(node);
  if (!CheckCNode(name, node)) {
    return nullptr;
  }

  // get corresponding OpAdapter
  OpAdapterPtr adpt = FindAdapter(node, training_);
  if (adpt == nullptr) {
    error_ = NOT_FOUND;
    return nullptr;
  }

  // get operator
  OperatorPtr op = nullptr;
  auto it_op = op_cache_.find(node.get());
  if (it_op != op_cache_.end()) {
    op = it_op->second;
  } else {
    if (cur_while_node_ == node) {
      op = adpt->generateDynOutputOp(node, cur_while_node_out_size_);
    } else {
      op = adpt->generate(node);
    }
  }

  // set attribute for primitive
  (void)adpt->setAttr(op, node);

  // add into cache
  (void)op_cache_.emplace(node.get(), op);

  DrawCNode(node, adpt);

  return op_cache_[node.get()];
}

OperatorPtr DfGraphConvertor::ConvertParameter(const AnfNodePtr node) {
  // convert Parameter in ANF to variable in DataFlow
  auto adpt = FindAdapter(node, training_);
  if (adpt == nullptr) {
    MS_LOG(EXCEPTION) << "Can not find adapter for Parameter";
  }
  auto op = adpt->generate(node);
  op_cache_[node.get()] = op;

  // build index for parameter using name
  std::string name = std::static_pointer_cast<Parameter>(node)->name();
  params_[name] = node;
  std::ostringstream ss;
  ss << "op" << node.get();
  op_draw_name_[node.get()] = ss.str();
  compute_sout_ << ss.str() << "[shape=octagon, label=\"" << name << "\"]" << endl;
  return op_cache_[node.get()];
}

void DfGraphConvertor::SaveParamFormat(const CNodePtr node) {
  AnfNodePtr op = node->input(0);
  if (IsValueNode<Primitive>(op)) {
    auto prim = GetValueNode<PrimitivePtr>(op);
    for (auto attr : prim->attrs()) {
      if (attr.first == "format" && attr.second->ToString() == "NCDHW") {
        std::string format = attr.second->ToString();
        auto inputs_size = node->size();
        for (size_t i = 1; i < inputs_size; i++) {
          auto input = node->input(i);
          if (input->isa<Parameter>()) {
            param_format_[input->DebugString()] = format;
            MS_LOG(DEBUG) << "Save Param " << input->DebugString() << " format: " << format;
          }
        }
        continue;
      }
    }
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
      GeTensorPtr ge_tensor = transform::TransformUtil::ConvertTensor(vec[i]->cast<MeTensorPtr>(), kOpFormat_NCHW);
      auto const_op = std::make_shared<Constant>(node->fullname_with_scope() + "/const/inputs/" + std::to_string(i));
      (void)const_op->set_attr_value(*ge_tensor);
      (void)const_op->update_output_desc_y(ge_tensor->GetTensorDesc());
      tuple_items->emplace_back(OutHandler(const_op, ""));
    } else {
      return FAILED;
    }
  }
  if (tuple_items->empty()) {
    return FAILED;
  }

  tuple_out_handle_cache_[node.get()] = tuple_items;
  return SUCCESS;
}

OperatorPtr DfGraphConvertor::ConvertValueNode(const ValueNodePtr node) {
  // convert valuenode in ANF to Const in DataFlow
  // find paramerte referenced by SymbolicKeyInstance of valuenode
  std::ostringstream ss;
  ss << "op" << node.get();
  op_draw_name_[node.get()] = ss.str();
  compute_sout_ << ss.str() << "[label= \"" << node->value()->ToString() << "\" shape=ellipse]" << endl;

  if (TryConvertValueNodeToMultiConst(node) == SUCCESS) {
    MS_LOG(INFO) << "Convert value node to multi Constant OP success";
    return nullptr;
  }

  OpAdapterPtr adpt = FindAdapter(node, training_);
  if (adpt == nullptr) {
    error_ = NOT_FOUND;
    return nullptr;
  }
  auto op = adpt->generate(node);
  // set const's attrs
  if (adpt->setAttr(op, "value", node->value()) != 0) {
    MS_LOG(WARNING) << "set attr value for const failed";
  }

  auto const_op = std::static_pointer_cast<Constant>(op);
  if (const_op == nullptr) {
    MS_LOG(ERROR) << "Get Constant operator failed";
    return nullptr;
  }
  auto ge_tensor = const_op->get_attr_value();
  auto ge_desc = ge_tensor.GetTensorDesc();
  (void)const_op->update_output_desc_y(ge_desc);

  op_cache_[node.get()] = op;
  return op_cache_[node.get()];
}

void DfGraphConvertor::DrawCNode(const CNodePtr node, const OpAdapterPtr adpt) {
  if (adpt == nullptr || node == nullptr) {
    MS_LOG(ERROR) << "Failed to draw apply node as adpt or node is nullptr!";
    return;
  }
  std::ostringstream ss;
  ss << "op" << node.get();
  op_draw_name_[node.get()] = ss.str();

  compute_sout_ << ss.str() << "[label=<";
  compute_sout_ << "<table border='1' cellborder='1'>" << endl;

  auto input_map = adpt->getInputMap();
  auto dyn_input_map = adpt->getDynInputMap();
  if (input_map.size() + dyn_input_map.size() > 0) {
    compute_sout_ << "<tr>";
    for (auto &it : input_map) {
      compute_sout_ << "<td port='" << it.first << "'>" << it.second.name << "</td>";
    }
    for (auto &it : dyn_input_map) {
      compute_sout_ << "<td port='" << it.first << "'>" << it.second.name << "</td>";
    }
    compute_sout_ << "</tr>" << endl;
  }

  compute_sout_ << "<tr><td colspan=\"" << (input_map.size() + dyn_input_map.size()) << "\">\"" << node->ToString()
                << ":" << GetCNodeTargetFuncName(node) << "\"</td></tr>" << endl;

  // print attrs' values
  auto atts = adpt->GetAttrsFromDrawGraph();
  for (auto &it : atts) {
    compute_sout_ << "<tr><td colspan=\"" << (input_map.size() + dyn_input_map.size()) << "\">\"" << it
                  << "\"</td></tr>";
  }

  adpt->clearAttrVect();

  compute_sout_ << "</table>> shape=plaintext]" << endl;
}
void DfGraphConvertor::RegisterAdapter(const std::string &name, OpAdapterPtr adpt) {
  OpAdapterMap::get()[name] = std::make_shared<OpAdapterDesc>(adpt);
}
void DfGraphConvertor::RegisterAdapter(const std::string &name, OpAdapterPtr train_adpt, OpAdapterPtr infer_adpt) {
  OpAdapterMap::get()[name] = std::make_shared<OpAdapterDesc>(train_adpt, infer_adpt);
}
}  // namespace transform
}  // namespace mindspore
