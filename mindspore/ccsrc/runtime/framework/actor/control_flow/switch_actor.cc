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

#include "runtime/framework/actor/control_flow/switch_actor.h"
#include "runtime/framework/actor/control_flow/entrance_actor.h"
#include "abstract/utils.h"
#include "runtime/framework/actor/output_actor.h"

namespace mindspore {
namespace runtime {
SwitchActor::SwitchActor(const std::string &name, const AID &memory_manager_aid,
                         const std::vector<KernelWithIndex> &parameters)
    : ControlActor(name, KernelTransformType::kSwitchActor, memory_manager_aid, parameters) {
  input_parameters_num_ = formal_parameters_.size() - kSwitchCondPos;
  input_device_tensors_.resize(input_parameters_num_);
}

void SwitchActor::Init() {
  // Init output data.
  output_branch_data_.resize(input_parameters_num_);
  for (size_t i = 0; i < output_branch_data_arrows_.size(); ++i) {
    auto &output_branch_data_arrows = output_branch_data_arrows_[i];
    auto &output_data = output_branch_data_[i];
    for (auto &data_arrow : output_branch_data_arrows) {
      MS_EXCEPTION_IF_NULL(data_arrow);
      auto data = std::make_unique<OpData<DeviceTensor>>(data_arrow->to_op_id_, nullptr, data_arrow->to_input_index_);
      (void)output_data.emplace_back(data_arrow->from_output_index_, std::move(data));
    }
  }
}

void SwitchActor::FetchInputRealParameter(OpContext<DeviceTensor> *const context) {
  MS_EXCEPTION_IF_NULL(context);
  auto &sequential_num = context->sequential_num_;
  input_nodes_ = input_real_parameters_[sequential_num];
  for_each(store_nodes_.begin(), store_nodes_.end(), [this](const auto &node) { input_nodes_.insert(node); });

  index_ = GetIndex(context);
  if (index_ >= output_branch_result_arrows_.size()) {
    MS_LOG(ERROR) << "Invalid index:" << index_ << " for switch actor:" << GetAID();
    return;
  }

  const auto &iter = input_nodes_.find(index_ + kSwitchCondPos);
  if (iter == input_nodes_.end() || iter->second.size() != input_parameters_num_) {
    MS_LOG(ERROR) << "Invalid index:" << index_ << " for switch actor:" << GetAID()
                  << " need node num:" << input_parameters_num_ << " current node num:" << iter->second.size();
    return;
  }
  for (size_t i = 0; i < iter->second.size(); ++i) {
    const auto &node = iter->second[i].first;
    size_t index = iter->second[i].second;
    if (node == nullptr) {
      input_device_tensors_[i] = nullptr;
      continue;
    }

    if (node->isa<ValueNode>()) {
      const auto &device_context = device_contexts_[i];
      MS_EXCEPTION_IF_NULL(device_context);
      auto device_tensor = DeviceTensorStore::GetInstance().Fetch(node.get(), device_context->GetDeviceAddressType());
      if (device_tensor == nullptr) {
        input_device_tensors_[i] = nullptr;
        continue;
      }
      input_device_tensors_[i] = device_tensor;
    } else if (node->kernel_info() != nullptr && AnfAlgo::OutputAddrExist(node, index, false)) {
      input_device_tensors_[i] = AnfAlgo::GetMutableOutputAddr(node, index, false).get();
    } else {
      input_device_tensors_[i] = nullptr;
    }
  }

  for (auto &output_data : output_branch_data_[index_]) {
    const auto &data = input_device_tensors_[output_data.first];
    MS_EXCEPTION_IF_NULL(output_data.second);
    output_data.second->data_ = data;
  }
}

bool SwitchActor::CheckRunningCondition(const OpContext<DeviceTensor> *context) const {
  return input_real_parameters_.at(context->sequential_num_).size() + store_nodes_.size() == input_parameters_num_;
}

void SwitchActor::SendOutput(OpContext<DeviceTensor> *const context) {
  MS_EXCEPTION_IF_NULL(context);

  // 1.Send result.
  for (const auto &result_arrow : output_branch_result_arrows_[index_]) {
    MS_EXCEPTION_IF_NULL(result_arrow);
    const auto iter = input_nodes_.find(index_ + kSwitchCondPos);
    if (iter == input_nodes_.end() || iter->second.empty()) {
      MS_LOG(ERROR) << "Invalid from index:" << result_arrow->from_output_index_ << " for switch actor" << GetAID();
      return;
    }

    const auto &src_node_with_index = iter->second[0];
    MS_EXCEPTION_IF_NULL(src_node_with_index.first);
    Async(result_arrow->to_op_id_, &OutputActor::CollectOutput, src_node_with_index.first, src_node_with_index.second,
          result_arrow->to_input_index_, context);
  }

  // 2.Send device tensor.
  for (auto &output_data : output_branch_data_[index_]) {
    MS_EXCEPTION_IF_NULL(output_data.second);
    Async(output_data.second->op_id_, &OpActor::RunOpData, output_data.second.get(), context);
  }

  // 3.Send real parameters.
  for (const auto &real_parameter_arrow : output_branch_real_parameter_arrows_[index_]) {
    MS_EXCEPTION_IF_NULL(real_parameter_arrow);
    const auto &iter = input_nodes_.find(index_ + kSwitchCondPos);
    if (iter == input_nodes_.end()) {
      MS_LOG(ERROR) << "Invalid from index:" << real_parameter_arrow->from_output_index_
                    << " for switch actor:" << GetAID();
      continue;
    }

    if (real_parameter_arrow->to_op_id_.Name().find("EntranceActor") != std::string::npos) {
      Async(real_parameter_arrow->to_op_id_, &EntranceActor::CollectRealParametersAndBranchId, iter->second, branch_id_,
            context);
    } else {
      Async(real_parameter_arrow->to_op_id_, &ControlActor::CollectRealParameter, iter->second,
            real_parameter_arrow->to_input_index_, context);
    }
  }
}

void SwitchActor::EraseInput(const OpContext<DeviceTensor> *const context) {
  MS_EXCEPTION_IF_NULL(context);
  const auto &iter = input_real_parameters_.find(context->sequential_num_);
  if (iter != input_real_parameters_.end()) {
    auto ret = input_real_parameters_.erase(context->sequential_num_);
    if (ret == 0) {
      MS_LOG(ERROR) << "Erase input data failed: " << GetAID() << ", sequential_num: " << context->sequential_num_;
    }
  }
}

size_t SwitchActor::GetIndex(const OpContext<DeviceTensor> *const context) const {
  MS_EXCEPTION_IF_NULL(context);

  const auto &nodes_iter = input_nodes_.find(0);
  if (nodes_iter == input_nodes_.end() || nodes_iter->second.empty()) {
    MS_LOG(ERROR) << "Cannot find input node for switch actor:" << GetAID();
    return 0;
  }

  const auto &index_node_with_index = nodes_iter->second[0];
  const auto &index_node = index_node_with_index.first;
  MS_EXCEPTION_IF_NULL(index_node);
  if (index_node->isa<ValueNode>()) {
    const auto &value_node = index_node->cast<ValueNodePtr>();
    const auto &value = value_node->value();
    MS_EXCEPTION_IF_NULL(value);
    if (value->isa<BoolImm>()) {
      return value->cast<BoolImmPtr>()->value() ? 1 : 0;
    } else {
      MS_LOG(ERROR) << "Invalid cond value node:" << index_node->DebugString() << " for switch actor:" << GetAID();
      return 0;
    }
  }

  MS_EXCEPTION_IF_NULL(index_node->kernel_info());
  if (!AnfAlgo::OutputAddrExist(index_node, index_node_with_index.second, false)) {
    MS_LOG(ERROR) << "Invalid output index:" << index_node_with_index.second
                  << " for node:" << index_node->DebugString();
    return 0;
  }

  DeviceTensor *device_tensor = AnfAlgo::GetMutableOutputAddr(index_node, index_node_with_index.second, false).get();
  MS_EXCEPTION_IF_NULL(device_tensor);
  TypeId type_id = AnfAlgo::GetOutputInferDataType(index_node, index_node_with_index.second);
  size_t size = abstract::TypeIdSize(type_id);
  if (size > sizeof(int64_t)) {
    MS_LOG(ERROR) << "Index must be Int type.";
    return 0;
  }

  int64_t index = 0;
  char buf[kMaxSwitchCondSize] = {0};
  ShapeVector host_shape;
  if (!device_tensor->SyncDeviceToHost(host_shape, size, type_id, static_cast<void *>(buf))) {
    MS_LOG(ERROR) << GetAID().Name() << " get index from device address failed, type id:" << std::to_string(type_id)
                  << ", device type:" << std::to_string(static_cast<int>(device_contexts_[0]->GetDeviceAddressType()));
    return 0;
  }

  if (type_id == TypeId::kNumberTypeInt32) {
    index = static_cast<int64_t>((static_cast<int32_t *>(static_cast<void *>(buf)))[0]);
  } else if (type_id == TypeId::kNumberTypeInt64) {
    index = (static_cast<int64_t *>(static_cast<void *>(buf)))[0];
  } else if (type_id == TypeId::kNumberTypeBool) {
    bool cond = (static_cast<bool *>(static_cast<void *>(buf)))[0];
    index = static_cast<int64_t>(cond ? 1 : 0);
  } else {
    MS_LOG(ERROR) << "Index must be Int type.";
    return 0;
  }

  // SwitchLayer node support negative index range [-size, -1].
  if (index < 0) {
    index += SizeToInt(input_parameters_num_ - 1);
  }
  return static_cast<size_t>(index);
}
}  // namespace runtime
}  // namespace mindspore
