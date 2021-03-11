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


#include "exchange_keys_kernel.h"

namespace mindspore {
namespace ps {
bool ExchangeKeysKernel::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace, const std::vector<AddressPtr> &outputs) {
  std::shared_ptr<FBBuilder> fbb = std::make_shared<FBBuilder>();  //todo zs
  bool response;
  size_t iter_num = kernel_context().curr_iter_num();
  size_t total_duration = kernel_context().value<size_t>(kCtxTotalTimeoutDuration);
  MS_LOG(INFO) << "Iteration number is " << iter_num << ", total duration is " << total_duration;

  //todo : put need_client_num:n  1228
  bool has_need_clients_num = kernel_context().has_value("client_num");
  if (has_need_clients_num)
    MS_LOG(INFO) << "kernel context has value client_num " << has_need_clients_num;
  else{
    MS_LOG(INFO) << "Put value client_num to kernel context";
    size_t n =6;
    kernel_context().put_value("client_num", n);
  }
  auto need_clients_num =  kernel_context().value<size_t>("client_num");

  //todo : put min_client_num:t  1228
  bool has_min_clients_num = kernel_context().has_value("min_client_num");
  if (has_min_clients_num)
    MS_LOG(INFO) << "kernel context has value min_client_num " << has_min_clients_num;
  else{
    MS_LOG(INFO) << "Put value min_client_num to kernel context";
    size_t t =3;
    kernel_context().put_value("min_client_num", t);
  }

  //todo: put U3_client_num:u3
  bool has_U3_clients_num = kernel_context().has_value("U3_client_num");
  if (has_U3_clients_num)
    MS_LOG(INFO) << "kernel context has value U3_client_num " << has_U3_clients_num;
  else{
    MS_LOG(INFO) << "Put value U3_client_num to kernel context";
    size_t u3 = cipher_mgr->GetClientNumRatio()*need_clients_num;
    kernel_context().put_value("U3_client_num", u3);
  }

  if(inputs.size()!=1) {
    MS_LOG(ERROR) << "ExchangeKeysKernel needs 1 input,but got " <<inputs.size();
    cipher_mgr->BuildExchangeKeysRsp(fbb, ResponseCode_SystemError, "ExchangeKeysKernel input num not match",std::to_string(CURRENT_TIME_MILLI.count()), iter_num);
    response = false;
  }else if(outputs.size()!=1) {
    MS_LOG(ERROR) << "ExchangeKeysKernel needs 1 output,but got " <<outputs.size();
    cipher_mgr->BuildExchangeKeysRsp(fbb, ResponseCode_SystemError, "ExchangeKeysKernel output num not match",std::to_string(CURRENT_TIME_MILLI.count()), iter_num);
    response = false;
  }else{
    void *req_data = inputs[0]->addr;
    const RequestExchangeKeys *exchange_keys_req = flatbuffers::GetRoot<RequestExchangeKeys>(req_data);
    response = cipher_mgr->ExchangeKeys(iter_num, std::to_string(CURRENT_TIME_MILLI.count()), exchange_keys_req, fbb);
    size_t cur_clients_num = cipher_mgr->getPublicKeysList().size();
    StopTimer();              // todo: the time in Timer is too short
    if (cur_clients_num >= need_clients_num) {
      MS_LOG(INFO) << "Get enough requests, stop Timer! ";
      StopTimer();
    }
  }
  GenOutput(outputs, fbb->GetBufferPointer(), fbb->GetSize());
  return response;
}

bool ExchangeKeysKernel::Reset() {
  MS_LOG(INFO) << "exchange keys kernel reset!";
  //cipher_mgr -> clearPublicKeysList();
  return true;
}
REG_ROUND_KERNEL(exchangeKeys, ExchangeKeysKernel)
} //namespace ps
} //namespace mindspore
