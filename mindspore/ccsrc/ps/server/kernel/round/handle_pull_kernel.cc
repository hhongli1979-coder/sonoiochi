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

#include "ps/server/kernel/round/handle_pull_kernel.h"
#include <vector>
#include <string>
#include "proto/ps.pb.h"
#include "proto/comm.pb.h"

namespace mindspore {
namespace ps {
void HandlePullKernel::Init(size_t) {
  train_engine_ = &TrainEngine::GetInstance();
  MS_EXCEPTION_IF_NULL(train_engine_);
  if (!train_engine_->IsInited()) {
    MS_LOG(EXCEPTION) << "Train engine must be initialized in server pipeline.";
    return;
  }
}

bool HandlePullKernel::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                              const std::vector<AddressPtr> &outputs) {
  PullReqMsg pull_req_msg;
  pull_req_msg.ParseFromArray(inputs[0]->addr, inputs[0]->size);
  std::string weight_full_name = pull_req_msg.key();
  MS_LOG(INFO) << "Pull weight full name is " << weight_full_name;

  auto addr = train_engine_->HandleBlockingPullMsg(weight_full_name);
  if (addr == nullptr) {
    MS_LOG(ERROR) << "Pull weight of " << weight_full_name << " failed.";
    return false;
  }
  PullRspMsg pull_rsp_msg;
  pull_rsp_msg.set_value(reinterpret_cast<char *>(addr->addr), addr->size);
  std::string pull_rsp_data = pull_rsp_msg.SerializeAsString();
  GenOutput(outputs, const_cast<char *>(pull_rsp_data.c_str()), pull_rsp_data.size());
  return true;
}

bool HandlePullKernel::Reset() { return true; }

REG_ROUND_KERNEL(pull, HandlePullKernel)
}  // namespace ps
}  // namespace mindspore
