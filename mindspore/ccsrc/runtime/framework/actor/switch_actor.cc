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

#include "runtime/framework/actor/switch_actor.h"
#include "runtime/framework/actor/output_actor.h"
#include "runtime/framework/actor/gather_actor.h"
#include "runtime/framework/actor/memory_manager_actor.h"
#include "mindrt/include/async/async.h"
#include "abstract/utils.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace runtime {
static std::unordered_map<AID, size_t> actor_run_num;

SwitchActor::SwitchActor(const std::string &name, DeviceContext *device_context, const CNodePtr &node,
                       const int branch_id,
            const int input_branch_id_num)
    : SwitchActorBase(name),
      device_context_(device_context),
      node_(node),
      local_branch_id_(branch_id),
      input_branch_id_num_(input_branch_id_num) {}

void SwitchActor::Init() {
  actor_run_num[GetAID()] = 0;
  // Init output data.
  output_data_.resize(output_branch_arrows_.size());
  for (size_t i = 0; i < output_branch_arrows_.size(); ++i) {
    auto &output_branch_arrow = output_branch_arrows_[i];
    auto &output_data = output_data_[i];
    for (auto &data_arrow : output_branch_arrow) {
      MS_EXCEPTION_IF_NULL(data_arrow);
      auto data = std::make_unique<OpData<DeviceTensor>>(data_arrow->to_op_id_, nullptr, data_arrow->to_input_index_);
      output_data.emplace_back(std::move(data));
    }
  }
}

void SwitchActor::RunOpData(OpData<DeviceTensor> *input_data, OpContext<DeviceTensor> *context) {
  MS_EXCEPTION_IF_NULL(context);
  MS_LOG(WARNING) << "hello boy ************************************ switch actor:" << GetAID()
                  << " receive data num:" << input_data->index_ << " data:" << input_data->data_;
  const auto &sequential_num = context->sequential_num_;
  auto &input_datas = input_datas_[sequential_num];
  input_datas[input_data->index_].push(input_data->data_);
  MS_LOG(WARNING) << "hello boy ************************************ switch actor:" << GetAID()
                  << " receive data index:" << input_data->index_
                  << " current num:" << input_datas_[sequential_num][input_data->index_].size();

  for (auto input_datas : input_datas_) {
    for ( auto input_data : input_datas.second) {
      MS_LOG(WARNING) << "hello boy *********************************** print actor:" << GetAID()
                      << "index:" << input_data.first << " num:" << input_data.second.size();
    }
  }

  // When all the inputs are collected, then allocate memory and callback launch.
  if (CheckLaunchCondition(context)) {
    FetchInputDeviceTensor(context);
    EraseInput(context);
    SendOutput(context);
  }
}

void SwitchActor::RunOpControl(AID *input_control, OpContext<DeviceTensor> *context) {
  MS_EXCEPTION_IF_NULL(context);
  auto &sequential_num = context->sequential_num_;
  MS_LOG(WARNING) << "hello boy ************************************ switch receive control from actor:"
                  << *input_control;
  if (input_controls_[sequential_num].find(input_control) == input_controls_[sequential_num].end()) {
    input_controls_[sequential_num][input_control] = 0;
  } 
  input_controls_[sequential_num][input_control]++;

  // When all the inputs are collected, then allocate memory and callback launch.
  if (CheckLaunchCondition(context)) {
    FetchInputDeviceTensor(context);
    EraseInput(context);
    SendOutput(context);
  }
}


void SwitchActor::CollectBranchId(const int branch_id, OpContext<DeviceTensor> *context) {
  MS_EXCEPTION_IF_NULL(context);
  auto &sequential_num = context->sequential_num_;
  input_branch_ids_[sequential_num].push(branch_id);
  MS_LOG(WARNING) << "hello boy ************************************* switch actor:" << GetAID()
                  << " collect branch id:" << branch_id;
}

void SwitchActor::Initialize(const ControlNodeParserPtr &parser) {
  std::vector<AnfNodePtr> inputs = node_->inputs();

  if (IsPrimitive(inputs[0], prim::kPrimSwitch)) {
    InitSwitch();
  } else if (IsPrimitive(inputs[0], prim::kPrimReturn)) {
    InitReturn(parser);
  } else {
    InitSwitchLayer();
  }
  backend_parameters_.resize(input_nodes_.size());
}

void SwitchActor::InitPartial(const AnfNodePtr &node, const size_t branch_id) {
  if (AnfAlgo::CheckPrimitiveType(node, prim::kPrimPartial)) {
    CNodePtr cnode = node->cast<CNodePtr>();

    // The inputs of the Partial node is:
    // [0] ValueNode<Primitive> kPartial.
    // [1] ValueNode<FuncGraphPtr>.
    // [2..] Inputs.
    const auto &node_inputs = cnode->inputs();
    if (node_inputs.size() <= kPartialFuncGraphPos) {
      MS_LOG(EXCEPTION) << "Invalid Partial node:" << AnfAlgo::GetNodeDebugString(cnode);
    }

    const auto &func_graph = GetValueNode<FuncGraphPtr>(node_inputs[kPartialFuncGraphPos]);
    if (func_graph->output()->isa<ValueNode>()) {
      AddInput(func_graph->output(), branch_id);
      return;
    }

    branch_func_graph_[branch_id] = func_graph;
    for (size_t j = kPartialInputStartPos; j < node_inputs.size(); ++j) {
      AddInput(node_inputs[j], branch_id);
    }
  } else {
    AddInput(node, branch_id);
  }
}

void SwitchActor::InitVectorSize(const size_t num) {
  branch_inputs_pos_.resize(num);
  branch_func_graph_.resize(num);
  output_branch_arrows_.resize(num);
  output_branch_result_arrows_.resize(num);
  output_branch_control_arrows_.resize(num);
  output_branch_branch_arrows_.resize(num);
}

void SwitchActor::InitReturn(const ControlNodeParserPtr &parser) {
  const auto &func_graph = node_->func_graph();
  MS_EXCEPTION_IF_NULL(func_graph);
  const auto &call_num = parser->GetCallNumByFuncGraph(func_graph);
  InitVectorSize(call_num);
  MS_LOG(WARNING) << "hello boy ************************************** init switch vector size:" << call_num;
  AddCommonInput(func_graph->output());
}

void SwitchActor::InitSwitch() {
  // The inputs of the switch node:
  // [0] ValueNode<Primitive> kSwitch.
  // [1] switch condition.
  // [2] Partial node: true branch.
  // [3] Partial node: false branch.
  std::vector<AnfNodePtr> inputs = node_->inputs();
  if (inputs.size() != kSwitchInputNum) {
    MS_LOG(EXCEPTION) << "Length of inputs of primitive " << prim::kPrimSwitch->name() << " is not equal 4";
  }

  InitVectorSize(kSwitchPartialNum);

  const auto cond_node = AnfAlgo::VisitKernelWithReturnType(inputs[kSwitchCondPos], 0);
  input_nodes_.push_back(cond_node);
  input_datas_num_++;
  // Init the two branches of switch node.
  InitPartial(inputs[kSwitchFalseBranchPos], static_cast<size_t>(false));
  InitPartial(inputs[kSwitchTrueBranchPos], static_cast<size_t>(true));
}

void SwitchActor::InitSwitchLayer() {
  // The inputs of the switch node:
  // [0] ValueNode<Primitive> kSwitchLayer.
  // [1] switchLayer index.
  // [2] MakeTuple node: tuple of branches.
  std::vector<AnfNodePtr> inputs = node_->inputs();
  if (inputs.size() != kSwitchLayerInputNum) {
    MS_LOG(EXCEPTION) << "Length of inputs of primitive " << prim::kPrimSwitchLayer->name() << " is not equal 3";
  }

  const auto cond_node = AnfAlgo::VisitKernelWithReturnType(inputs[kSwitchLayerCondPos], 0);
  input_nodes_.push_back(cond_node);
  input_datas_num_++;

  // The second input of SwitchLayer is maketuple node, which includes all branches.
  auto branch_nodes = inputs[kSwitchLayerBranchPos]->cast<CNodePtr>()->inputs();
  InitVectorSize(branch_nodes.size() - 1);

  // Parse all branches.
  for (size_t i = 1; i < branch_nodes.size(); ++i) {
    if (AnfAlgo::CheckPrimitiveType(branch_nodes[i], prim::kPrimPartial)) {
      InitPartial(branch_nodes[i], i - 1);
    } else if (branch_nodes[i]->isa<ValueNode>()) {
      branch_func_graph_[i - 1] = GetValueNode<FuncGraphPtr>(branch_nodes[i]);
    }
  }
}

void SwitchActor::AddCommonInput(const AnfNodePtr &node) {
  for (size_t i = 0; i < branch_inputs_pos_.size(); ++i) {
    AddInput(node, i);
  }
}

size_t SwitchActor::FetchDataNodePosition(const AnfNodePtr &data_node) const {
  const auto data_node_with_index = AnfAlgo::VisitKernelWithReturnType(data_node, 0);
  const auto &iter = find(input_nodes_.begin(), input_nodes_.end(), data_node_with_index);
  if (iter == input_nodes_.end()) {
    MS_LOG(EXCEPTION) << "Data node: " << AnfAlgo::GetNodeDebugString(data_node)
                      << " is not exist in switch actor:" << GetAID();
  }
  return iter - input_nodes_.begin();
}

void SwitchActor::AddInput(const KernelWithIndex node_with_index, const size_t branch) {
  MS_LOG(WARNING) << "hello boy *********************************** switch actor:" << GetAID()
                  << " add input node:" << AnfAlgo::GetNodeDebugString(node_with_index.first)
                  << " index:" << node_with_index.second << " branch:" << branch;
  const auto &node = node_with_index.first;

  if (AnfAlgo::CheckPrimitiveType(node_, prim::kPrimReturn) && node->isa<Parameter>() && HasAbstractRef(node)) {
    MS_LOG(WARNING) << "hello boy ********************************* return switch actor" << GetAID()
                    << "add device store weight node" << AnfAlgo::GetNodeDebugString(node);
    const auto iter = find(input_nodes_.begin(), input_nodes_.end(), node_with_index);
    if (iter != input_nodes_.end()) {
      branch_inputs_pos_[branch].push_back(iter - input_nodes_.begin());
      return;
    }
    device_tensor_store_keys_.push_back({input_nodes_.size(), node.get()});
    branch_inputs_pos_[branch].push_back(input_nodes_.size());
    input_nodes_.push_back(node_with_index);
    return;
  }

  if (node->isa<ValueNode>()) {
    MS_LOG(WARNING) << "hello boy ********************************* switch actor" << GetAID()
                    << "add value node" << AnfAlgo::GetNodeDebugString(node);
    const auto iter = find(input_nodes_.begin(), input_nodes_.end(), node_with_index);
    if (iter != input_nodes_.end()) {
      branch_inputs_pos_[branch].push_back(iter - input_nodes_.begin());
      return;
    }
    device_tensor_store_keys_.push_back({input_nodes_.size(), node.get()});
    branch_inputs_pos_[branch].push_back(input_nodes_.size());
    input_nodes_.push_back(node_with_index);
    return;
  }

  // Switch actor only receives parameter, updatestate node output is U, need to be skipped.
  if (node->isa<Parameter>() && HasAbstractRef(node)) {
    MS_LOG(WARNING) << "hello boy ********************************* switch actor" << GetAID() << "skip weight node"
                    << AnfAlgo::GetNodeDebugString(node);
    return;
  }

  MS_LOG(WARNING) << "hello boy ********************************* switch actor" << GetAID() << "add parameter node"
                  << AnfAlgo::GetNodeDebugString(node);
  auto iter = find(input_nodes_.begin(), input_nodes_.end(), node_with_index);
  if (iter == input_nodes_.end()) {
    branch_inputs_pos_[branch].push_back(input_nodes_.size());
    input_nodes_.push_back(node_with_index);
    ++input_datas_num_;
  } else {
    branch_inputs_pos_[branch].push_back(iter - input_nodes_.begin());
  }
}

void SwitchActor::AddInput(const AnfNodePtr &node, const size_t branch) {
  if (AnfAlgo::CheckPrimitiveType(node, prim::kPrimUpdateState) || HasAbstractMonad(node)) {
    return;
  }

  const auto &real_input = AnfAlgo::VisitKernelWithReturnType(node, 0);
  MS_LOG(WARNING) << " hello boy ***********************************  switch actor:" << GetAID()
                  << " add input:" << AnfAlgo::GetNodeDebugString(real_input.first) << " index:" << real_input.second;

  if (AnfAlgo::CheckPrimitiveType(real_input.first, prim::kPrimMakeTuple)) {
    const auto &inputs = real_input.first->cast<CNodePtr>()->inputs();
    for (size_t i = kMakeTupleInputStartPos; i < inputs.size();++i) {
      AddInput(inputs[i], branch);
    }
  } else if (IsCallNode(real_input.first)) {
    std::vector<AnfNodePtr> call_nodes;
    const auto call_output_num = FetchOutputSizebyCallNode(real_input.first, &call_nodes);
    MS_LOG(WARNING) << "hello boy ***************************** call output num:" << call_output_num;

    if (call_output_num <= 0) {
      MS_LOG(EXCEPTION) << "Invalid ouput num for call input:" << AnfAlgo::GetNodeDebugString(real_input.first);
    }
    for (size_t i = 0; i < call_output_num; ++i) {
      AddInput({real_input.first, i}, branch);
    }
  } else {
    AddInput(real_input, branch);
  }
}

size_t SwitchActor::GetIndex(OpContext<DeviceTensor> *context) {
  if (input_branch_id_num_ != 0) {
    if (input_branch_ids_.find(context->sequential_num_) == input_branch_ids_.end() ||
        input_branch_ids_[context->sequential_num_].empty()) {
      MS_LOG(EXCEPTION) << "Invalid branch id for actor:" << GetAID();
    }
    size_t branch_id = input_branch_ids_[context->sequential_num_].top();
    input_branch_ids_[context->sequential_num_].pop();
    MS_LOG(WARNING) << "hello boy ************************************* switch actor:" << GetAID()
                    << " use branch id input:" << branch_id
                    << " current num:" << input_branch_ids_[context->sequential_num_].size();
    if (branch_id_to_index_.find(branch_id) == branch_id_to_index_.end()) {
      MS_LOG(EXCEPTION) << "Invalid branch id for switch actor:" << GetAID() << " branch id:" << branch_id;
    }
    MS_LOG(WARNING) << "hello boy ****************************************** switch actor get branch id:" << branch_id;
    return branch_id_to_index_[branch_id];
  }

  DeviceTensor *device_tensor = input_device_tensors_[0];
  if (device_tensor == nullptr) {
    MS_LOG(EXCEPTION) << "Index of switch actor is empty:" << GetAID();
  }
  auto inputs = node_->inputs();
  TypeId type_id = AnfAlgo::GetOutputInferDataType(inputs[kSwitchCondPos], 0);
  size_t size = abstract::TypeIdSize(type_id);
  if (size > sizeof(int64_t)) {
    MS_LOG(EXCEPTION) << "Index must be Int type.";
  }
  MS_LOG(WARNING) << "hello boy ***************************************** switch actor:" << GetAID()
                  << "Index type:" << type_id << " size:" << size;
  int64_t index = 0;
  char buf[kMaxSwitchCondSize] = {0};
  ShapeVector host_shape;
  device_tensor->SyncDeviceToHost(host_shape, size, type_id, static_cast<void *>(buf));
  MS_LOG(WARNING) << "hello boy ***************************************** switch actor:" << GetAID() << " sync ok";

  if (type_id == TypeId::kNumberTypeInt32) {
    index = static_cast<int64_t>((static_cast<int32_t *>(static_cast<void *>(buf)))[0]);
  } else if (type_id == TypeId::kNumberTypeInt64) {
    index = (static_cast<int64_t *>(static_cast<void *>(buf)))[0];
  } else if (type_id == TypeId::kNumberTypeBool) {
    bool cond = (static_cast<bool *>(static_cast<void *>(buf)))[0];
    index = static_cast<int64_t>(cond ? 1 : 0);
  } else {
    MS_LOG(EXCEPTION) << "Index must be Int type.";
  }

  // SwitchLayer node support negative index range [-size, -1].
  if (index < 0) {
    index += branch_func_graph_.size();
  }
  return static_cast<size_t>(index);
}

bool SwitchActor::CheckLaunchCondition(OpContext<DeviceTensor> *context) const {
  MS_EXCEPTION_IF_NULL(context);
  if (input_datas_num_ != 0) {
    auto data_iter = input_datas_.find(context->sequential_num_);
    if (data_iter == input_datas_.end()) {
      MS_LOG(WARNING) << "hello boy *************************************** switch actor:" << GetAID()
                      << " check launch, need data:" << input_datas_num_ << " current:0";
      return false;
    }
    if (data_iter->second.size() != input_datas_num_) {
      MS_LOG(WARNING) << "hello boy *************************************** switch actor:" << GetAID()
                      << " check launch,need data : " << input_datas_num_ << " current:" << data_iter->second.size();
      return false;
    }
    for (const auto &input_stack : data_iter->second) {
      if (input_stack.second.empty()) {
        MS_LOG(WARNING) << "hello boy *************************************** switch actor:" << GetAID()
                        << " check launch,need data : " << input_datas_num_ << " input:" << input_stack.first
                        << " is empty";
        return false;
      }
    }
  }

  if (input_controls_num_ != 0) {
    auto data_iter = input_controls_.find(context->sequential_num_);
    if (data_iter == input_controls_.end()) {
      MS_LOG(WARNING) << "hello boy *************************************** switch actor:" << GetAID()
                      << " check launch, need control:" << input_controls_num_ << " current:0";
      return false;
    }
    if (data_iter->second.size() != input_controls_num_) {
      MS_LOG(WARNING) << "hello boy *************************************** switch actor:" << GetAID()
                      << " check launch,need control : " << input_controls_num_
                      << " current:" << data_iter->second.size();
      return false;
    }
    for (const auto &input_stack : data_iter->second) {
      if (input_stack.second <= 0) {
        MS_LOG(WARNING) << "hello boy *************************************** switch actor:" << GetAID()
                        << " check launch,need data : " << input_controls_num_ << " input aid:" << input_stack.first
                        << " is empty";
        return false;
      }
    }
  }

  MS_LOG(WARNING) << "hello boy *************************************** switch actor:" << GetAID()
                  << "data:" << input_datas_num_ << " control:" << input_controls_num_ << " can launch";
  return true;
}

void SwitchActor::FetchInputDeviceTensor(OpContext<DeviceTensor> *context) {
  actor_run_num[GetAID()]++;
  MS_EXCEPTION_IF_NULL(context);
  MS_LOG(WARNING) << "hello boy ******************************************** switch actor launch:" << GetAID()
                  << " step:" << actor_run_num[GetAID()];
  input_device_tensors_.resize(input_nodes_.size());
  auto data_iter = input_datas_.find(context->sequential_num_);
  if (data_iter != input_datas_.end()) {
    for (auto &input_data : data_iter->second) {
      input_device_tensors_[input_data.first] = input_data.second.top();
      MS_LOG(WARNING) << "hello boy ********************************************* switch actor:" << GetAID()
                      << " get input total:" << input_nodes_.size() << " index:" << input_data.first;
      if (input_data.second.top() == nullptr) {
        MS_LOG(WARNING) << "hello boy ********************************************* input num:" << input_data.first
                        << "  for node:" << AnfAlgo::GetNodeDebugString(input_nodes_[input_data.first].first)
                        << " for actor:" << GetAID() << " is empty";
      }
      input_data.second.pop();
      MS_LOG(WARNING) << "hello boy ******************************************** actor:" << GetAID()
                      << " index:" << input_data.first << " pop, current num:" << input_data.second.size();
    }
  }

  for (const auto &device_tensor_store_key : device_tensor_store_keys_) {
    auto device_tensor =
      DeviceTensorStore::GetInstance().Fetch(device_tensor_store_key.second, device_context_->GetDeviceAddressType());
    if (device_tensor == nullptr) {
      std::string error_info =
        GetAID().Name() + " get device tensor store failed: " + device_tensor_store_key.second->DebugString() +
        ", device type:" + std::to_string(static_cast<int>(device_context_->GetDeviceAddressType()));
      SET_OPCONTEXT_FAIL_RET_WITH_ERROR((*context), error_info);
    }
    input_device_tensors_[device_tensor_store_key.first] = device_tensor;
    MS_LOG(WARNING) << "hello boy ********************************************* switch actor:" << GetAID()
                  << " get input total:" << input_nodes_.size() << " index:" << device_tensor_store_key.first;
  }

  auto control_iter = input_controls_.find(context->sequential_num_);
  if (control_iter != input_controls_.end()) {
    for (auto &input_control : control_iter->second) {
      input_control.second--;
    }
  }
  /*
  MS_LOG(WARNING) << "hello boy ************************************ value print switch actor:" << GetAID() << " print start";
  for (size_t i = 0; i < input_device_tensors_.size(); ++i) {
    const auto tensor = input_device_tensors_[i];

    TypeId type_id = AnfAlgo::GetOutputInferDataType(input_nodes_[i].first, 0);
    size_t size = abstract::TypeIdSize(type_id);
    if (size > sizeof(int64_t)) {
      MS_LOG(EXCEPTION) << "Index must be Int type.";
    }

    int64_t index = 0;
    char buf[10] = {0};
    ShapeVector host_shape;
    tensor->SyncDeviceToHost(host_shape, size, type_id, static_cast<void *>(buf));

    if (type_id == TypeId::kNumberTypeInt32) {
      index = static_cast<int64_t>((static_cast<int32_t *>(static_cast<void *>(buf)))[0]);
    } else if (type_id == TypeId::kNumberTypeInt64) {
      index = (static_cast<int64_t *>(static_cast<void *>(buf)))[0];
    } else if (type_id == TypeId::kNumberTypeBool) {
    } else {
      MS_LOG(WARNING) << "hello boy ******************************************* value print type:" << type_id;
    }
    MS_LOG(WARNING) << "hello boy ************************************ value print switch actor:" << GetAID() << " value:" << index;
  }
  MS_LOG(WARNING) << "hello boy ************************************ value print switch actor:" << GetAID() << " print end";
  */
}

void SwitchActor::SendOutput(OpContext<DeviceTensor> *context) {
  MS_EXCEPTION_IF_NULL(context);
  auto index = GetIndex(context);
  if (index >= output_branch_arrows_.size()) {
    MS_LOG(EXCEPTION) << "Switch actor invalid index:" << index;
  }
  MS_LOG(WARNING) << "hello boy ******************************************** switch actor:" << GetAID()
                  << " index:" << index;

  if (local_branch_id_ >= 0) {
    const auto &branch_arrows = output_branch_branch_arrows_[index];
    for (const auto &branch_arrow : branch_arrows) {
      MS_LOG(WARNING) << "hello boy ************************************* switch actor:" << GetAID()
                      << " send branch id:" << local_branch_id_ << " to:" << branch_arrow;
      Async(branch_arrow, &GatherActor::CollectBranchId, local_branch_id_, context);    
    }
  }

  auto &output_branch_arrow = output_branch_arrows_[index];
  auto &output_data = output_data_[index];
  for (size_t i = 0; i < output_branch_arrow.size(); ++i) {
    auto &data_arrow = output_branch_arrow[i];
    auto &data = output_data[i];
    MS_EXCEPTION_IF_NULL(data_arrow);
    MS_EXCEPTION_IF_NULL(data);
    data->data_ = input_device_tensors_[data_arrow->from_output_index_];

    TypeId type_id = AnfAlgo::GetOutputInferDataType(input_nodes_[data_arrow->from_output_index_].first, 0);
    size_t size = abstract::TypeIdSize(type_id);
    if (size > sizeof(int64_t)) {
      MS_LOG(EXCEPTION) << "Index must be Int type.";
    }

    int64_t index = 0;
    char buf[10] = {0};
    ShapeVector host_shape;
    input_device_tensors_[data_arrow->from_output_index_]->SyncDeviceToHost(host_shape, size, type_id,
                                                                            static_cast<void *>(buf));

    if (type_id == TypeId::kNumberTypeInt32) {
      index = static_cast<int64_t>((static_cast<int32_t *>(static_cast<void *>(buf)))[0]);
    } else if (type_id == TypeId::kNumberTypeInt64) {
      index = (static_cast<int64_t *>(static_cast<void *>(buf)))[0];
    } else if (type_id == TypeId::kNumberTypeBool) {
    } else {
      MS_LOG(WARNING) << "hello boy ******************************************* value print type:" << type_id;
    }
    MS_LOG(WARNING) << "hello boy *********************************** send addr:" << data->data_ << " from:" << GetAID()
                    << " to:" << data_arrow->to_op_id_ << " send value:" << index
                    << " index:" << data_arrow->from_output_index_;
    Async(data_arrow->to_op_id_, &OpActor::RunOpData, data.get(), context);
  }

  // Send result.
  auto &output_branch_result_arrow = output_branch_result_arrows_[index];
  for (size_t i = 0; i < output_branch_result_arrow.size(); ++i) {
    auto &result_arrow = output_branch_result_arrow[i];
    MS_EXCEPTION_IF_NULL(result_arrow);
    size_t from_index = result_arrow->from_output_index_;
    MS_LOG(WARNING) << "hello boy ************************************* switch send result num:" << from_index
                  << "  from:" << GetAID() << "  result addr:" << input_device_tensors_[from_index];
    for (const auto &backend_node : backend_parameters_[from_index]) {
      MS_LOG(WARNING) << "hello boy ************************************* switch send result front node:"
                    << AnfAlgo::GetNodeDebugString(input_nodes_[from_index].first)
                    << " backend node:" << AnfAlgo::GetNodeDebugString(backend_node.first);
      MS_LOG(WARNING) << "hello boy ************************************* check graph in bankend node:"
                      << (backend_node.first->func_graph() == nullptr ? "null"
                                                                      : backend_node.first->func_graph()->ToString());
      if (AnfAlgo::GetMutableOutputAddr(backend_node.first, backend_node.second).get() ==
          input_device_tensors_[from_index]) {
        MS_LOG(WARNING) << "hello boy ********************************************* switch actor:" << GetAID()
                      << " send result num:" << result_arrow->to_input_index_;
        Async(result_arrow->to_op_id_, &OutputActor::CollectOutput, backend_node.first, backend_node.second,
              result_arrow->to_input_index_, context);
        break;
      }
      MS_LOG(WARNING) << "hello boy ********************************** check end.";
    }
  }

  // Send output control.
  auto source_aid = const_cast<AID *>(&GetAID());
  for (auto &output_control : output_branch_control_arrows_[index]) {
    MS_LOG(WARNING) << "hello boy ****************************************** switch actor send control arrow to:"
                  << output_control;
    Async(output_control, &OpActor::RunOpControl, source_aid, context);
  }
}

void SwitchActor::EraseInput(OpContext<DeviceTensor> *context) {
  MS_EXCEPTION_IF_NULL(context);
  auto data_iter = input_datas_.find(context->sequential_num_);
  bool is_data_empty = true;
  if (data_iter != input_datas_.end()) {
    for (const auto &input_data : data_iter->second) {
      if (!input_data.second.empty()) {
        is_data_empty = false;
        break;
      }
    }
  }
  if (is_data_empty) {
    auto ret = input_datas_.erase(context->sequential_num_);
    MS_LOG(WARNING) << "hello boy *********************************************** switch actor clear input:"
                    << GetAID();
    if (ret == 0) {
      std::string error_info = "Erase input data failed: " + GetAID().Name();
      SET_OPCONTEXT_FAIL_RET_WITH_ERROR((*context), error_info);
    }
  }

  if (input_controls_num_ != 0) {
    auto control_iter = input_controls_.find(context->sequential_num_);
    bool is_control_empty = true;
    if (control_iter != input_controls_.end()) {
      for (const auto &input_control : control_iter->second) {
        if (input_control.second>0) {
          is_control_empty = false;
          break;
        }
      }
    }
    if (is_control_empty) {
      auto ret = input_controls_.erase(context->sequential_num_);
      MS_LOG(WARNING) << "hello boy *********************************************** switch actor clear control input:"
                      << GetAID();
      if (ret == 0) {
        std::string error_info = "Erase input control failed: " + GetAID().Name();
        SET_OPCONTEXT_FAIL_RET_WITH_ERROR((*context), error_info);
      }
    }
  }
}

void SwitchActor::SendMemoryFreeReq(OpContext<DeviceTensor> *context) {
  Async(memory_manager_aid_, &MemoryManagerActor::FreeMemory, &input_device_tensors_, device_context_, context);
}

void SwitchActor::FetchInputNode(const ControlNodeParserPtr &parser) {

  for (size_t i = 0; i < input_nodes_.size(); ++i) {
    const auto &input_node = input_nodes_[i].first;

    if (input_node->isa<Parameter>() && HasAbstractRef(input_node)) {
      const auto &backend_weight = parser->FetchBackendNodebyWeightNode(input_node);
      if (backend_weight == nullptr) {
     //   MS_LOG(EXCEPTION) << "Cannot find backend node for weight node:" << AnfAlgo::GetNodeDebugString(input_node);
        continue;
      }

      MS_LOG(WARNING) << "hello boy *************************** get backend node:"
                      << AnfAlgo::GetNodeDebugString(backend_weight)
                      << " for weight node:" << AnfAlgo::GetNodeDebugString(input_node);
      backend_parameters_[i].push_back({backend_weight, 0});
      continue;
    }

    MS_LOG(WARNING) << "hello boy ***************************************** fetch for actor:" << GetAID()
                    << " input:" << AnfAlgo::GetNodeDebugString(input_node) << " start";
    backend_parameters_[i] = parser->FetchBackendInputNodeByFrontNode(input_node);
    MS_LOG(WARNING) << "hello boy ***************************************** fetch for actor:" << GetAID()
                    << " input:" << AnfAlgo::GetNodeDebugString(input_node) << " end";
  }
  MS_LOG(WARNING) << "hello boy ***************************************** print switch front to backend node start";
  for (size_t i = 0; i < backend_parameters_.size(); ++i) {
    const auto &inputs = backend_parameters_[i];
    for (const auto &input : inputs) {
      MS_LOG(WARNING) << "hello boy *********************************** switch actor input:"
                      << AnfAlgo::GetNodeDebugString(input_nodes_[i].first)
                      << " from node:" << AnfAlgo::GetNodeDebugString(input.first) << " index:" << input.second;
    }
  }
  MS_LOG(WARNING) << "hello boy ***************************************** print switch front to backend node end";
}

}  // namespace runtime
}  // namespace mindspore
