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

#include "ps/server/kernel/round/exchange_keys_kernel.h"
#include <vector>
#include <utility>
#include <memory>

namespace mindspore {
namespace ps {
bool ExchangeKeysKernel::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                const std::vector<AddressPtr> &outputs) {
  std::shared_ptr<FBBuilder> fbb = std::make_shared<FBBuilder>();  // todo zs
  bool response;
  size_t iter_num = kernel_context().curr_iter_num();
  size_t total_duration = kernel_context().value<size_t>(kCtxTotalTimeoutDuration);
  MS_LOG(INFO) << "Iteration number is " << iter_num << ", total duration is " << total_duration;

  if (inputs.size() != 1) {
    MS_LOG(ERROR) << "ExchangeKeysKernel needs 1 input,but got " << inputs.size();
    cipher_mgr->BuildExchangeKeysRsp(fbb, schema::ResponseCode_SystemError, "ExchangeKeysKernel input num not match",
                                     std::to_string(CURRENT_TIME_MILLI.count()), iter_num);
    response = false;
  } else if (outputs.size() != 1) {
    MS_LOG(ERROR) << "ExchangeKeysKernel needs 1 output,but got " << outputs.size();
    cipher_mgr->BuildExchangeKeysRsp(fbb, schema::ResponseCode_SystemError, "ExchangeKeysKernel output num not match",
                                     std::to_string(CURRENT_TIME_MILLI.count()), iter_num);
    response = false;
  } else {
    if (Counter::GetInstance().IsCountEnough(name_)) {
      MS_LOG(ERROR) << "Current amount for ExchangeKeysKernel is enough.";
      cipher_mgr->BuildExchangeKeysRsp(fbb, schema::ResponseCode_OutOfTime,
                                       "Current amount for ExchangeKeysKernel is enough.",
                                       std::to_string(CURRENT_TIME_MILLI.count()), iter_num);
      GenOutput(outputs, fbb->GetBufferPointer(), fbb->GetSize());
      return false;
    }
    void *req_data = inputs[0]->addr;
    const schema::RequestExchangeKeys *exchange_keys_req = flatbuffers::GetRoot<schema::RequestExchangeKeys>(req_data);
    int32_t iter_client = (size_t)exchange_keys_req->iteration();
    if (iter_num != (size_t)iter_client) {
      MS_LOG(ERROR) << "ExchangeKeysKernel iteration invalid. servertime is " << iter_num;
      MS_LOG(ERROR) << "ExchangeKeysKernel iteration invalid. clienttime is " << iter_client;
      cipher_mgr->BuildExchangeKeysRsp(fbb, schema::ResponseCode_OutOfTime, "iter num is error.",
                                       std::to_string(CURRENT_TIME_MILLI.count()), iter_num);
      response = false;
      GenOutput(outputs, fbb->GetBufferPointer(), fbb->GetSize());
      return response;
    }

    response = cipher_mgr->ExchangeKeys(iter_num, std::to_string(CURRENT_TIME_MILLI.count()), exchange_keys_req, fbb);
    if (response) {
      Counter::GetInstance().ReportCount(name_, exchange_keys_req->fl_id()->str());
    }
  }
  GenOutput(outputs, fbb->GetBufferPointer(), fbb->GetSize());
  return response;
}

bool ExchangeKeysKernel::Reset() {
  MS_LOG(INFO) << "exchange keys kernel reset!";
  Counter::GetInstance().ResetCount(name_);
  StopTimer();
  return true;
}
REG_ROUND_KERNEL(exchangeKeys, ExchangeKeysKernel)
}  // namespace ps
}  // namespace mindspore
