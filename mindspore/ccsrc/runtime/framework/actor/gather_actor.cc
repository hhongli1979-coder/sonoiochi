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
#include "runtime/framework/actor/memory_manager_actor.h"
#include "runtime/framework/actor/loop_count_actor.h"
#include "mindrt/include/async/async.h"
#include "abstract/utils.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace runtime {

GatherActor::GatherActor(const std::string &name, const std::vector<AnfNodePtr> &parameters, const AID loop_count_aid)
    : OpActor(name), data_nodes_(parameters), loop_count_aid_(loop_count_aid) {
  input_datas_num_ = data_nodes_.size();
}

size_t GatherActor::FetchDataNodePosition(const AnfNodePtr &data_node) const {
  const auto &iter = find(data_nodes_.begin(), data_nodes_.end(), data_node);
  if (iter == data_nodes_.end()) {
    MS_LOG(EXCEPTION) << "Data node: " << data_node->fullname_with_scope()
                      << " is not exist in gather actor:" << GetAID();
  }
  return iter - data_nodes_.begin();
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
    input_op_datas_.erase(context->sequential_num_);
  }
}

void GatherActor::SendOutput(OpContext<DeviceTensor> *context) {
  MS_EXCEPTION_IF_NULL(context);

  // Send output data.
  for (auto &op_arrow : output_op_arrows_) {
    MS_EXCEPTION_IF_NULL(op_arrow);
    if (IntToSize(op_arrow->from_output_index_) >= input_device_tensors_.size()) {
      std::string error_info = "The output index is out of range: " + std::to_string(op_arrow->from_output_index_) +
                               " total size:" + std::to_string(input_device_tensors_.size());
      SET_OPCONTEXT_FAIL_RET_WITH_ERROR((*context), error_info);
    }
    auto device_address = input_device_tensors_[op_arrow->from_output_index_];
    auto data = std::make_shared<OpData<DeviceTensor>>(op_arrow->to_op_id_, device_address, op_arrow->to_input_index_);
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

  // Send graph output result.
  for (const auto &result_arrow : output_result_arrows_) {
    MS_EXCEPTION_IF_NULL(result_arrow);
    size_t from_index = result_arrow->from_output_index_;
    MS_LOG(ERROR) << "hello boy *********************************************** gather actor send from:" << from_index;
    const auto &front_node = data_nodes_[from_index];
    for (const auto &backend_node : front_to_backend_parameter_[front_node]) {
      if (AnfAlgo::GetMutableOutputAddr(backend_node.first, backend_node.second).get() == input_device_tensors_[from_index]) {
        MS_LOG(ERROR) << "hello boy *********************************************** gather actor send result:"
                      << GetAID();
        Async(result_arrow->to_op_id_, &OutputActor::CollectOutput, backend_node.first, backend_node.second,
              result_arrow->to_input_index_, context);      
      }
    }
  }
}

void GatherActor::FetchInputDeviceTensor(OpContext<DeviceTensor> *context) {
  MS_EXCEPTION_IF_NULL(context);

  if (input_device_tensors_.empty()) {
    input_device_tensors_.resize(input_datas_num_);
  }

  MS_LOG(ERROR) << "hello boy ************************************** GatherActor::FetchInputDeviceTensor";
  auto data_iter = input_op_datas_.find(context->sequential_num_);
  if (data_iter != input_op_datas_.end()) {
    for (auto &input_data : data_iter->second) {
      MS_LOG(ERROR) << "hello boy ************************************** GatherActor::FetchInputDeviceTensor index:"
                    << input_data->index_ << "  vector size:" << input_datas_num_;
      MS_EXCEPTION_IF_NULL(input_data);
      input_device_tensors_[input_data->index_] = input_data->data_;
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
      MS_LOG(ERROR) << "hello boy ************************************** GatherActor::CheckLaunchCondition current:"
                    << data_iter->second.size() << " total:" << input_datas_num_;
      for (const auto &node : data_nodes_) {
        MS_LOG(ERROR) << "hello boy ********************************* gather actor data node:"
                      << AnfAlgo::GetNodeDebugString(node);
      }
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

}  // namespace runtime
}  // namespace mindspore
