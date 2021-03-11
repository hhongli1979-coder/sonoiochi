/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

# include "get_keys_kernel.h"

namespace mindspore {
namespace ps {
bool GetKeysKernel::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace, const std::vector<AddressPtr> &outputs) {
  std::shared_ptr<FBBuilder> fbb = std::make_shared<FBBuilder>();
  bool response;
  size_t iter_num = kernel_context().curr_iter_num();
  size_t total_duration = kernel_context().value<size_t>(kCtxTotalTimeoutDuration);
  MS_LOG(INFO) << "Iteration number is " << iter_num << ", total duration is " << total_duration;

  //todo:  put need_client_num
  bool has_need_clients_num = kernel_context().has_value("client_num");
  if (has_need_clients_num) {
    MS_LOG(INFO) << "kernel context has value client_num " << has_need_clients_num;
  }else{
    MS_LOG(INFO) << "Put value client_num to kernel context";
    size_t t =10;
    kernel_context().put_value("client_num", t);
  }

  if(inputs.size()!=1) {
    MS_LOG(ERROR) << "EGetKeysKernel needs 1 input,but got " <<inputs.size();
    cipher_mgr->BuildGetKeys(fbb, ResponseCode_SystemError, iter_num, std::to_string(CURRENT_TIME_MILLI.count()), false);
    response = false;
  }else if(outputs.size()!=1) {
    MS_LOG(ERROR) << "ExchangeKeysKernel needs 1 output,but got " <<outputs.size();
    cipher_mgr->BuildGetKeys(fbb, ResponseCode_SystemError, iter_num, std::to_string(CURRENT_TIME_MILLI.count()),false);
    response = false;
  }else{
    void *req_data = inputs[0]->addr;
    const GetExchangeKeys *get_exchange_keys_req = flatbuffers::GetRoot<GetExchangeKeys>(req_data);
    response = cipher_mgr->GetKeys(iter_num,  std::to_string(CURRENT_TIME_MILLI.count()), get_exchange_keys_req, fbb);
  }
  GenOutput(outputs, fbb->GetCurrentBufferPointer(), fbb->GetSize());
  return response;
}

bool GetKeysKernel::Reset() {
  MS_LOG(INFO) << "get keys kernel reset!";
  cipher_mgr->clearGetKeys();
  return true;
}

REG_ROUND_KERNEL(getKeys, GetKeysKernel)

} //namespace ps
} //namespace mindspore

