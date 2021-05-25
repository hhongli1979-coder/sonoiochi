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
#include "runtime/framework/actor/memory_manager_actor.h"
#include "mindrt/include/async/async.h"
#include "abstract/utils.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace runtime {

size_t GatherActor::FetchDataNodePosition(const AnfNodePtr &data_node) const {
  const auto &iter = find(data_nodes_.begin(), data_nodes_.end(), data_node);
  if (iter == data_nodes_.end()) {
    MS_LOG(EXCEPTION) << "Data node: " << data_node->fullname_with_scope()
                      << " is not exist in gather actor:" << GetAID();
  }
  return iter - data_nodes_.begin();
}

void GatherActor::Initialize(const FrontToBackendNodeWithContext &front_to_backend_parameter) {
  input_datas_num_ = data_nodes_.size();
  device_tensors_.resize(input_datas_num_);
  device_contexts_.resize(input_datas_num_);
  MS_LOG(ERROR) << "hello boy ************************************** GatherActor::Initialize num:" << input_datas_num_;

  for (size_t i = 0; i < input_datas_num_; ++i) {
    MS_LOG(ERROR) << "hello boy ************************************** GatherActor::Initialize";
    const auto &node = data_nodes_[i];
    auto iter = front_to_backend_parameter.find(node);
    if (iter == front_to_backend_parameter.end()) {
      MS_LOG(EXCEPTION) << "Cannot find backend node of front node:" << AnfAlgo::GetNodeDebugString(node);
    }
    const auto &backend_node = iter->second.first;
    auto device_context = iter->second.second;

    MS_LOG(ERROR) << "hello boy ************************************** GatherActor::Initialize";
    TypeId output_type_id = AnfAlgo::GetOutputDeviceDataType(backend_node, 0);
    MS_LOG(ERROR) << "hello boy ************************************** GatherActor::Initialize";
    if (output_type_id == kTypeUnknown) {
      MS_LOG(ERROR) << "hello boy ************************************** GatherActor::Initialize";
      output_type_id = AnfAlgo::GetOutputInferDataType(backend_node, 0);
      MS_LOG(ERROR) << "hello boy ************************************** GatherActor::Initialize";
    }

    MS_LOG(ERROR) << "hello boy ************************************** GatherActor::Initialize";
    size_t tensor_size = AnfAlgo::GetOutputTensorMemSize(backend_node, 0);
    MS_LOG(ERROR) << "hello boy ************************************** GatherActor::Initialize";
    const std::string format = AnfAlgo::GetOutputFormat(backend_node, 0);
    MS_LOG(ERROR) << "hello boy ************************************** GatherActor::Initialize format:" << format;
    device_tensors_[i] = device_context->CreateDeviceAddress(nullptr, tensor_size, format, output_type_id);
    device_tensors_[i]->set_ref_count(60);
    device_tensors_[i]->set_original_ref_count(30);
    MS_LOG(ERROR) << "hello boy ************************************** GatherActor::Initialize";
    device_contexts_[i] = device_context;
    MS_LOG(ERROR) << "hello boy ************************************** GatherActor::Initialize";
  }
  auto loop_count_actor_name = graph_compiler_info.name_ + "_LoopCountActor";
  auto actor = FetchActor(loop_count_actor_name);
  if (actor == nullptr) {
    continue;
  }
  const auto &loop_count_actor = dynamic_cast<LoopCountActor *>(actor);
  loop_count_aid_ = loop_count_actor->GetAID();
  MS_LOG(ERROR) << "hello boy ************************************** GatherActor::Initialize";
}

void GatherActor::RunOpData(OpDataPtr<DeviceTensor> input_data, OpContext<DeviceTensor> *context) {
  MS_LOG(ERROR) << "hello boy ************************************** GatherActor::RunOpData";
  MS_EXCEPTION_IF_NULL(context);

  MS_LOG(ERROR) << "hello boy ************************************** GatherActor::RunOpData";
  auto sequential_num = context->sequential_num_;
  input_op_datas_[sequential_num].emplace_back(input_data);

  MS_LOG(ERROR) << "hello boy ************************************** GatherActor::RunOpData";
  if (CheckLaunchCondition(context)) {
    MS_LOG(ERROR) << "hello boy ************************************** GatherActor::RunOpData";
    FetchInputDeviceTensor(context);
    MS_LOG(ERROR) << "hello boy ************************************** GatherActor::RunOpData";
    SendOutput(context);
    MS_LOG(ERROR) << "hello boy ************************************** GatherActor::RunOpData";
    FreeMemory(context);
    MS_LOG(ERROR) << "hello boy ************************************** GatherActor::RunOpData";
  }
}

void GatherActor::SendOutput(OpContext<DeviceTensor> *context) const {
  MS_EXCEPTION_IF_NULL(context);

  // Send output data.
  for (auto &op_arrow : output_op_arrows_) {
    MS_EXCEPTION_IF_NULL(op_arrow);
    if (IntToSize(op_arrow->from_output_index_) >= device_tensors_.size()) {
      std::string error_info = "The output index is out of range: " + std::to_string(op_arrow->from_output_index_) +
                               " total size:" + std::to_string(device_tensors_.size());
      SET_OPCONTEXT_FAIL_RET_WITH_ERROR((*context), error_info);
    }
    auto device_address = device_tensors_[op_arrow->from_output_index_];
    auto data = std::make_shared<OpData<DeviceTensor>>(op_arrow->to_op_id_, device_address.get(), op_arrow->to_input_index_);
    Async(op_arrow->to_op_id_, &OpActor::RunOpData, data, context);
  }

  // Send output control.
  auto source_aid = const_cast<AID *>(&GetAID());
  for (auto &output_control : output_op_controls_) {
    Async(output_control, &OpActor::RunOpControl, source_aid, context);
  }

  if (branch_id_ > kInvalidBranchID) {
    Async(loop_count_aid_, &LoopCountActor::RunBranchControl, branch_id_, context);  
  }
}

void GatherActor::FetchInputDeviceTensor(OpContext<DeviceTensor> *context) {
  MS_EXCEPTION_IF_NULL(context);

  MS_LOG(ERROR) << "hello boy ************************************** GatherActor::FetchInputDeviceTensor";
  auto data_iter = input_op_datas_.find(context->sequential_num_);
  if (data_iter != input_op_datas_.end()) {
    for (auto &input_data : data_iter->second) {
      MS_LOG(ERROR) << "hello boy ************************************** GatherActor::FetchInputDeviceTensor index:"
                    << input_data->index_ << "  vector size:" << device_tensors_.size();
      MS_EXCEPTION_IF_NULL(input_data);
      MS_LOG(ERROR) << "hello boy ************************************** GatherActor::FetchInputDeviceTensor";
      MS_EXCEPTION_IF_NULL(input_data->data_);
      auto src_ptr = input_data->data_->GetMutablePtr();
      MS_LOG(ERROR) << "hello boy ************************************** GatherActor::FetchInputDeviceTensor";
      MS_EXCEPTION_IF_NULL(src_ptr);
      device_tensors_[input_data->index_]->set_ptr(src_ptr);
      MS_LOG(ERROR) << "hello boy ************************************** GatherActor::FetchInputDeviceTensor";
      input_data->data_->Reset();
      MS_LOG(ERROR) << "hello boy ************************************** GatherActor::FetchInputDeviceTensor";
    }
  }

  MS_LOG(ERROR) << "hello boy ************************************** GatherActor::FetchInputDeviceTensor";
}

bool GatherActor::CheckLaunchCondition(OpContext<DeviceTensor> *context) const {
  MS_EXCEPTION_IF_NULL(context);
  MS_LOG(ERROR) << "hello boy ************************************** GatherActor::CheckLaunchCondition";
  if (input_datas_num_ != 0) {
    auto data_iter = input_op_datas_.find(context->sequential_num_);
    if (data_iter == input_op_datas_.end()) {
      MS_LOG(ERROR) << "hello boy ************************************** GatherActor::CheckLaunchCondition";
      return false;
    }
    if (data_iter->second.size() != input_datas_num_) {
      MS_LOG(ERROR) << "hello boy ************************************** GatherActor::CheckLaunchCondition";
      return false;
    }
  }

  if (input_controls_num_ != 0) {
    auto control_iter = input_op_controls_.find(context->sequential_num_);
    if (control_iter == input_op_controls_.end()) {
      MS_LOG(ERROR) << "hello boy ************************************** GatherActor::CheckLaunchCondition";
      return false;
    }
    if (control_iter->second.size() != input_controls_num_) {
      MS_LOG(ERROR) << "hello boy ************************************** GatherActor::CheckLaunchCondition";
      return false;
    }
  }
  MS_LOG(ERROR) << "hello boy ************************************** GatherActor::CheckLaunchCondition";
  return true;
}

void GatherActor::FreeMemory(OpContext<DeviceTensor> *context) {
  MS_LOG(ERROR) << "hello boy ************************************** GatherActor::FreeMemory";
  auto data_iter = input_op_datas_.find(context->sequential_num_);
  auto data_list = data_iter->second;
  MS_LOG(ERROR) << "hello boy ************************************** GatherActor::FreeMemory";
  std::vector<DeviceTensor *> free_list;
  MS_LOG(ERROR) << "hello boy ************************************** GatherActor::FreeMemory";
  for_each(data_list.begin(), data_list.end(), [&free_list](auto data) { free_list.emplace_back(data->data_); });
  MS_LOG(ERROR) << "hello boy ************************************** GatherActor::FreeMemory";
  Async(memory_manager_aid_, &MemoryManagerActor::FreeMemory, free_list, device_contexts_[0], context);
  MS_LOG(ERROR) << "hello boy ************************************** GatherActor::FreeMemory";
  input_op_datas_.erase(context->sequential_num_);
  MS_LOG(ERROR) << "hello boy ************************************** GatherActor::FreeMemory";
}

}  // namespace runtime
}  // namespace mindspore
