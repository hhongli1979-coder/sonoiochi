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

#include "runtime/framework/actor/gather_actor.h"
#include "runtime/framework/actor/output_actor.h"
#include "runtime/framework/actor/switch_actor.h"
#include "runtime/framework/actor/memory_manager_actor.h"
#include "runtime/framework/actor/loop_count_actor.h"
#include "mindrt/include/async/async.h"
#include "abstract/utils.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace runtime {
void GatherActor::Init() {
  input_datas_num_ = data_nodes_.size();
  input_device_tensors_.resize(input_datas_num_);
  output_data_by_output_index_.resize(input_datas_num_);

  for (auto &data_arrow : output_data_arrows_) {
    MS_EXCEPTION_IF_NULL(data_arrow);
    MS_LOG(WARNING) << "hello boy *************************************  from index:" << data_arrow->from_output_index_;
    if (IntToSize(data_arrow->from_output_index_) >= input_datas_num_) {
      MS_LOG(EXCEPTION) << "The output index is out of range: " << GetAID().Name();
    }

    auto data = std::make_unique<OpData<DeviceTensor>>(data_arrow->to_op_id_, nullptr, data_arrow->to_input_index_);
    output_data_.emplace_back(data.get());
    output_data_by_output_index_[data_arrow->from_output_index_].emplace_back(std::move(data));
  }
}

size_t GatherActor::FetchDataNodePosition(const AnfNodePtr &data_node) const {
  const auto &iter = find(data_nodes_.begin(), data_nodes_.end(), data_node);
  if (iter == data_nodes_.end()) {
    for (const auto &node : data_nodes_) {
      MS_LOG(WARNING) << "hello boy ************************************* gather input node:"
                      << AnfAlgo::GetNodeDebugString(node);
    }
    MS_LOG(EXCEPTION) << "Data node: " << AnfAlgo::GetNodeDebugString(data_node)
                      << " is not exist in gather actor:" << GetAID();
  }
  return iter - data_nodes_.begin();
}

void GatherActor::RunOpData(OpData<DeviceTensor> *input_data, OpContext<DeviceTensor> *context) {
  MS_EXCEPTION_IF_NULL(context);
  MS_LOG(WARNING) << "hello boy **************************************** input data num:" << input_data->index_;
  auto sequential_num = context->sequential_num_;
  input_datas_[sequential_num][input_data->index_].push(input_data->data_);

  if (CheckLaunchCondition(context)) {
    FetchInputDeviceTensor(context);
    EraseInput(context);
    SendOutput(context);
  }
}

void GatherActor::RunOpControl(AID *input_control, OpContext<DeviceTensor> *context) {
  MS_EXCEPTION_IF_NULL(context);
  auto &sequential_num = context->sequential_num_;
  input_op_controls_[sequential_num].emplace_back(input_control);

  // When all the inputs are collected, then allocate memory and callback launch.
  if (CheckLaunchCondition(context)) {
    // Infer kernel shape and update abstract info for dynamic shape kernel.
    FetchInputDeviceTensor(context);
    EraseInput(context);
    SendOutput(context);
  }
}

void GatherActor::FetchBackendInputNode(const FuncGraphPtr &func_graph,
                                        const std::vector<AnfNodePtr> &origin_parameters_order,
                                        const FrontToBackendNodeWithContext &front_to_backend_parameters,
                                        const FuncGraphToParameter &func_graph_to_parameters,
                                        const std::unordered_map<AnfNodePtr, AnfNodePtr> &front_to_backend_kernel) {
  const auto func_iter = func_graph_to_parameters.find(func_graph);
  if (func_iter == func_graph_to_parameters.end()) {
    return;
  }

  std::vector<AnfNodePtr> graph_inputs;
  for (const auto &input : func_graph->get_inputs()) {
    // Monad input would not send to gather actor.
    if (HasAbstractMonad(input) ||
        (input->isa<Parameter>() && AnfAlgo::IsParameterWeight(input->cast<ParameterPtr>()))) {
      continue;
    }
    graph_inputs.emplace_back(input);
  }

  // Collect all backend input node to gather, There are two situations:
  // 1. The parameter from the host data source.
  // 2. Output the kernel actor.
  for (const auto parameters : func_iter->second) {
    if (parameters.size() != graph_inputs.size()) {
      for (const auto &parameter : parameters) {
        MS_LOG(WARNING) << "hello boy *********************************** parameter:"
                      << AnfAlgo::GetNodeDebugString(parameter);
      }
      for (const auto &parameter : graph_inputs) {
        MS_LOG(WARNING) << "hello boy *********************************** input:"
                      << AnfAlgo::GetNodeDebugString(parameter);
      }
      MS_LOG(EXCEPTION) << "Parameters num is invalid, current:" << parameters.size() << " need:" << graph_inputs.size()
                        << " func_graph:" << func_iter->first->ToString();
    }

    for (size_t i = 0; i < parameters.size(); ++i) {
      if (parameters[i]->isa<Parameter>()) {
        // Input node is a parameter from host data source actor.
        std::vector<AnfNodePtr> invalid_inputs;
        std::vector<AnfNodePtr> front_inputs =
          FetchInputNodeByParameter(parameters[i], origin_parameters_order, &invalid_inputs, func_graph_to_parameters);

        for (const auto &front_input : front_inputs) {
          const auto node_with_index = AnfAlgo::VisitKernelWithReturnType(front_input, 0);

          if (node_with_index.first->isa<Parameter>()) {
            const auto &iter = front_to_backend_parameters.find(parameters[i]);
            if (iter == front_to_backend_parameters.end()) {
              MS_LOG(EXCEPTION) << "Cannot find backend node of node:"
                                << AnfAlgo::GetNodeDebugString(node_with_index.first);
            }
            front_to_backend_parameter_[graph_inputs[i]].push_back({iter->second.first, 0});
          } else {
            const auto iter = front_to_backend_kernel.find(node_with_index.first);
            if (iter == front_to_backend_kernel.end()) {
              MS_LOG(EXCEPTION) << "Cannot find actor of front node:"
                                << AnfAlgo::GetNodeDebugString(node_with_index.first);
            }
            front_to_backend_parameter_[graph_inputs[i]].push_back({iter->second, node_with_index.second});
          }
        }
      } else if (parameters[i]->isa<ValueNode>()) {
        front_to_backend_parameter_[graph_inputs[i]].push_back({parameters[i], 0});
      } else {
        // Input node is a cnode.
        const auto node_with_index = AnfAlgo::VisitKernelWithReturnType(parameters[i], 0);
        const auto iter = front_to_backend_kernel.find(node_with_index.first);
        if (iter == front_to_backend_kernel.end()) {
          MS_LOG(EXCEPTION) << "Cannot find backend node of node:"
                            << AnfAlgo::GetNodeDebugString(node_with_index.first);
        }
        front_to_backend_parameter_[graph_inputs[i]].push_back({iter->second, node_with_index.second});
      }
    }
  }
}

void GatherActor::CollectBranchId(const int branch_id, OpContext<DeviceTensor> *context) {
  MS_EXCEPTION_IF_NULL(context);
  auto &sequential_num = context->sequential_num_;
  input_branch_ids_[sequential_num] = branch_id;
  MS_LOG(WARNING) << "hello boy ************************************* gather actor:" << GetAID()
                  << " collect branch id:" << branch_id;
  // When all the inputs are collected, then allocate memory and callback launch.
  if (CheckLaunchCondition(context)) {
    // Infer kernel shape and update abstract info for dynamic shape kernel.
    FetchInputDeviceTensor(context);
    EraseInput(context);
    SendOutput(context);
  }
}

void GatherActor::SendOutput(OpContext<DeviceTensor> *context) const {
  MS_EXCEPTION_IF_NULL(context);
  // Branch arrow and result arrow must be executed before the data arrow and control arrow, otherwise the output
  // actor may receive the loop count message first and cause the output to be abnormal.

  if (find(output_branch_arrows_.begin(), output_branch_arrows_.end(), switch_aid_) != output_branch_arrows_.end()) {
    int branch_id = input_branch_id_;
    MS_LOG(WARNING) << "hello boy ****************************************** gather send branch id:" << branch_id
                    << " from actor:" << GetAID() << " to:" << switch_aid_;
    Async(switch_aid_, &SwitchActor::CollectBranchId, branch_id, context);
  }
  if (find(output_branch_arrows_.begin(), output_branch_arrows_.end(), gather_aid_) != output_branch_arrows_.end()) {
    MS_LOG(WARNING) << "hello boy ****************************************** gather send branch id:" << local_branch_id_
                    << " from actor:" << GetAID() << " to:" << gather_aid_;
    Async(gather_aid_, &GatherActor::CollectBranchId, local_branch_id_, context);
  }
  if (find(output_branch_arrows_.begin(), output_branch_arrows_.end(), loop_count_aid_) !=
      output_branch_arrows_.end()) {
    Async(loop_count_aid_, &LoopCountActor::CollectBranchId, local_branch_id_, context);
  }
  if (find(output_branch_arrows_.begin(), output_branch_arrows_.end(), output_aid_) != output_branch_arrows_.end()) {
    Async(output_aid_, &OutputActor::CollectBranchId, local_branch_id_, context);
  }

  // Send graph output result.
  for (const auto &result_arrow : output_result_arrows_) {
    MS_EXCEPTION_IF_NULL(result_arrow);
    size_t from_index = result_arrow->from_output_index_;
    const auto &front_node = data_nodes_[from_index];
    for (const auto &backend_node : front_to_backend_parameter_.at(front_node)) {
      if (AnfAlgo::GetMutableOutputAddr(backend_node.first, backend_node.second).get() ==
          input_device_tensors_[from_index]) {
        MS_LOG(WARNING) << "hello boy ********************************************* gather actor:" << GetAID()
                      << " send result num:" << result_arrow->to_input_index_;
        Async(result_arrow->to_op_id_, &OutputActor::CollectOutput, backend_node.first, backend_node.second,
              result_arrow->to_input_index_, context);
        break;
      }
    }
  }

  // Send output data.
  for (auto &output_data : output_data_) {
    MS_EXCEPTION_IF_NULL(output_data);
    MS_LOG(WARNING) << "hello boy *********************************** send addr:" << output_data->data_
                  << " from:" << GetAID() << " to:" << output_data->op_id_;
    Async(output_data->op_id_, &OpActor::RunOpData, output_data, context);
  }

  // Send output control.
  auto source_aid = const_cast<AID *>(&GetAID());
  for (auto &output_control : output_control_arrows_) {
    Async(output_control, &OpActor::RunOpControl, source_aid, context);
  }
}

void GatherActor::FetchInputDeviceTensor(OpContext<DeviceTensor> *context) {
  MS_EXCEPTION_IF_NULL(context);
  MS_LOG(WARNING) << "hello boy ******************************************** actor launch:" << GetAID();
  auto data_iter = input_datas_.find(context->sequential_num_);
  if (data_iter != input_datas_.end()) {
    for (auto &input_data : data_iter->second) {
      input_device_tensors_[input_data.first] = input_data.second.top();
      input_data.second.pop();
    }
  }

  for (const auto &device_tensor_store_key : device_tensor_store_keys_) {
    const auto &device_context = device_contexts_[device_tensor_store_key.first];
    MS_EXCEPTION_IF_NULL(device_context);
    auto device_tensor =
      DeviceTensorStore::GetInstance().Fetch(device_tensor_store_key.second, device_context->GetDeviceAddressType());
    if (device_tensor == nullptr) {
      std::string error_info =
        GetAID().Name() + " get device tensor store failed: " + device_tensor_store_key.second->DebugString() +
        ", device type:" + std::to_string(static_cast<int>(device_context->GetDeviceAddressType()));
      SET_OPCONTEXT_FAIL_RET_WITH_ERROR((*context), error_info);
    }
    input_device_tensors_[device_tensor_store_key.first] = device_tensor;
    MS_LOG(WARNING) << "hello boy ********************************************* gather actor:" << GetAID()
                  << " get input total:" << data_nodes_.size() << " index:" << device_tensor_store_key.first;
  }

  MS_LOG(WARNING) << "hello boy ************************************ print start";
  for (size_t i = 0; i < input_device_tensors_.size(); ++i) {
    const auto tensor = input_device_tensors_[i];

    TypeId type_id = AnfAlgo::GetOutputInferDataType(data_nodes_[i], 0);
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
      MS_LOG(ERROR) << "Index must be Int type.";
    }
    MS_LOG(WARNING) << "hello boy ************************************ value:" << index;
  }
  MS_LOG(WARNING) << "hello boy ************************************ print end";

  for (size_t i = 0; i < output_data_by_output_index_.size(); ++i) {
    const auto &data = input_device_tensors_[i];
    for (auto &output_data : output_data_by_output_index_[i]) {
      MS_EXCEPTION_IF_NULL(output_data);
      output_data->data_ = data;
    }
  }

  if (input_branch_id_num_ != 0) {
    input_branch_id_ = input_branch_ids_[context->sequential_num_];
  }
}

bool GatherActor::CheckLaunchCondition(OpContext<DeviceTensor> *context) const {
  MS_EXCEPTION_IF_NULL(context);
  MS_LOG(WARNING) << "hello boy ************************************************ check gather launch cond, need data:"
                << input_datas_num_ << " control:" << input_controls_num_;
  if (input_datas_num_ != 0) {
    auto data_iter = input_datas_.find(context->sequential_num_);
    if (data_iter == input_datas_.end()) {
      return false;
    }
    if (data_iter->second.size() + device_tensor_store_keys_.size() != input_datas_num_) {
      return false;
    }
    for (const auto &input_stack : data_iter->second) {
      if (input_stack.second.empty()) {
        return false;
      }
    }
  }

  if (input_controls_num_ != 0) {
    auto control_iter = input_op_controls_.find(context->sequential_num_);
    if (control_iter == input_op_controls_.end()) {
      return false;
    }
    if (control_iter->second.size() != input_controls_num_) {
      return false;
    }
  }

  if (input_branch_id_num_ != 0) {
    auto branch_id_iter = input_branch_ids_.find(context->sequential_num_);
    if (branch_id_iter == input_branch_ids_.end()) {
      return false;
    }
  }
  return true;
}

void GatherActor::EraseInput(OpContext<DeviceTensor> *context) {
  MS_EXCEPTION_IF_NULL(context);
  auto data_iter = input_datas_.find(context->sequential_num_);
  bool is_empty = true;
  if (data_iter != input_datas_.end()) {
    for (const auto &input_data : data_iter->second) {
      if (!input_data.second.empty()) {
        is_empty = false;
        break;
      }
    }
  }
  if (is_empty) {
    auto ret = input_datas_.erase(context->sequential_num_);
    if (ret == 0) {
      std::string error_info = "Erase input data failed: " + GetAID().Name();
      SET_OPCONTEXT_FAIL_RET_WITH_ERROR((*context), error_info);
    }
  }

  if (input_controls_num_ != 0) {
    auto ret = input_op_controls_.erase(context->sequential_num_);
    if (ret == 0) {
      std::string error_info = "Erase input controls failed: " + GetAID().Name();
      SET_OPCONTEXT_FAIL_RET_WITH_ERROR((*context), error_info);
    }
  }

  if (input_branch_id_num_ != 0) {
    auto ret = input_branch_ids_.erase(context->sequential_num_);
    if (ret == 0) {
      std::string error_info = "Erase input branch id failed: " + GetAID().Name();
      SET_OPCONTEXT_FAIL_RET_WITH_ERROR((*context), error_info);
    }
  }
}
}  // namespace runtime
}  // namespace mindspore
