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

#include "runtime/framework/actor/loop_count_actor.h"
#include "runtime/framework/actor/data_source_actor.h"
#include "runtime/framework/actor/kernel_actor.h"
#include "runtime/framework/actor/output_actor.h"
#include "mindrt/include/async/async.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace runtime {
void LoopCountActor::RunOpControl(AID *input_control, OpContext<DeviceTensor> *context) {
  MS_LOG(ERROR) << "hello boy *********************************************** RunOpControl";
  MS_EXCEPTION_IF_NULL(context);
  auto sequential_num = context->sequential_num_;
  input_op_controls_[sequential_num].emplace_back(input_control);

  if (CheckLaunchCondition(context)) {
    SendOutput(context);
  }
}

void LoopCountActor::SendOutput(OpContext<DeviceTensor> *context) {
  MS_EXCEPTION_IF_NULL(context);
  auto sequential_num = context->sequential_num_;
  auto ret = input_op_controls_.erase(sequential_num);
  if (ret == 0) {
    std::string error_info = "Erase input controls failed: " + GetAID().Name();
    SET_OPCONTEXT_FAIL_RET_WITH_ERROR((*context), error_info);
  }
  current_count_++;
  MS_LOG(ERROR) << "hello boy ***************************************** loop count actor,current count:"
                << current_count_ << " total:" << loop_count_;
  MS_LOG(INFO) << "Loop count actor(" << GetAID().Name() << ") running, loop count: " << loop_count_
               << ", current count: " << current_count_;

  // Send loop count to output actor.
  Async(output_aid_, &OutputActor::CollectLoopCount, current_count_, context);

  if (current_count_ == loop_count_) {
    MS_LOG(ERROR) << "hello boy ***************************************** loop count actor return";
    current_count_ = 0;
    return;
  }

  // Send output control.
  for (auto &data_source_aid : data_source_aids_) {
    Async(data_source_aid, &DataSourceActor::FetchData, context);
  }
  auto source_aid = const_cast<AID *>(&GetAID());
  for (auto &kernel_aid : no_input_kernel_aids_) {
    Async(kernel_aid, &KernelActor::RunOpControl, source_aid, context);
  }
}

void LoopCountActor::RunBranchControl(const int branch_id, OpContext<DeviceTensor> *context) {
  MS_LOG(ERROR) << "hello boy *********************************************** RunBranchControl";
  MS_EXCEPTION_IF_NULL(context);
  branch_id_ = branch_id;

  if (CheckLaunchCondition(context)) {
    SendOutput(context);
  }
}

bool LoopCountActor::CheckLaunchCondition(OpContext<DeviceTensor> *context) {
  MS_EXCEPTION_IF_NULL(context);
  auto sequential_num = context->sequential_num_;
  MS_LOG(ERROR) << "hello boy *********************************** branch id:" << branch_id_
                << " branch num:" << branch_id_to_input_controls_num_[branch_id_]
                << " current num:" << input_op_controls_[sequential_num].size();
  if (branch_id_ == kInvalidBranchID) {
    return false;
  }

  if (branch_id_ >= SizeToInt(branch_id_to_input_controls_num_.size())) {
    MS_LOG(ERROR) << "Branch id is invalid, id:" << branch_id_
                  << " total branch num:" << branch_id_to_input_controls_num_.size();
  }
  return input_op_controls_[sequential_num].size() == branch_id_to_input_controls_num_[branch_id_];
}

}  // namespace runtime
}  // namespace mindspore
