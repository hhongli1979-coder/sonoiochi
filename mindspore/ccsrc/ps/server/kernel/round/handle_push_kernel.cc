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

#include "ps/server/kernel/round/handle_push_kernel.h"
#include <vector>
#include <string>
#include "proto/ps.pb.h"
#include "proto/comm.pb.h"

namespace mindspore {
namespace ps {
void HandlePushKernel::Init(size_t) {
  train_engine_ = &TrainEngine::GetInstance();
  MS_EXCEPTION_IF_NULL(train_engine_);
  if (!train_engine_->IsInited()) {
    MS_LOG(EXCEPTION) << "Train engine must be initialized in server pipeline.";
    return;
  }
}

bool HandlePushKernel::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                              const std::vector<AddressPtr> &outputs) {
  PushMsg push_msg;
  push_msg.ParseFromArray(inputs[0]->addr, inputs[0]->size);
  std::string weight_full_name = push_msg.key();

  PushInputs push_params;
  for (int i = 0; i < push_msg.kv_size(); i++) {
    auto &kv = push_msg.kv(i);
    MS_LOG(INFO) << "kv name is " << kv.name();
    auto name = kv.name();
    auto &value = kv.value();
    push_params[name].input_addr = const_cast<char *>(value.c_str());
    push_params[name].input_size = value.size();
  }
  train_engine_->HandlePushMsg(weight_full_name, push_params);

  std::string str = "success";
  GenOutput(outputs, const_cast<char *>(str.c_str()), str.size());
  return true;
}

bool HandlePushKernel::Reset() { return true; }

REG_ROUND_KERNEL(push, HandlePushKernel)
}  // namespace ps
}  // namespace mindspore
