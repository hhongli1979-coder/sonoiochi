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

#include "ps/server/kernel/round/get_secrets_kernel.h"
#include <vector>
#include <memory>
#include <string>
#include "mindarmour/cipher/cipher_mgr.h"

namespace mindspore {
namespace ps {
void GetSecretsKernel::Init(size_t required_cnt) { cipher_mgr = &mindarmour::CipherMgr::GetInstance(); }

bool GetSecretsKernel::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                              const std::vector<AddressPtr> &outputs) {
  bool response = true;
  std::shared_ptr<FBBuilder> fbb = std::make_shared<FBBuilder>();

  size_t iter_num = kernel_context().curr_iter_num();
  std::string next_timestamp = std::to_string(CURRENT_TIME_MILLI.count());

  if (inputs.size() != 1) {
    MS_LOG(ERROR) << "GetSecretsKernel needs 1 input,but got " << inputs.size();
    cipher_mgr->BuildGetSecretsRsp(fbb, schema::ResponseCode_SystemError, iter_num, next_timestamp, 0);
    response = false;
    GenOutput(outputs, fbb->GetBufferPointer(), fbb->GetSize());
    return response;
  }
  if (outputs.size() != 1) {
    MS_LOG(ERROR) << "GetSecretsKernel needs 1 output,but got " << outputs.size();
    cipher_mgr->BuildGetSecretsRsp(fbb, schema::ResponseCode_SystemError, iter_num, next_timestamp, 0);
    response = false;
    GenOutput(outputs, fbb->GetBufferPointer(), fbb->GetSize());
    return response;
  }

  if (Counter::GetInstance().IsCountEnough(name_)) {
    MS_LOG(ERROR) << "Current amount for GetSecretsKernel is enough.";
    cipher_mgr->BuildGetSecretsRsp(fbb, schema::ResponseCode_OutOfTime, iter_num, next_timestamp, 0);
    GenOutput(outputs, fbb->GetBufferPointer(), fbb->GetSize());
    return false;
  }

  void *req_data = inputs[0]->addr;
  const schema::GetShareSecrets *get_secrets_req = flatbuffers::GetRoot<schema::GetShareSecrets>(req_data);
  int32_t iter_client = (size_t)get_secrets_req->iteration();
  if (iter_num != (size_t)iter_client) {
    MS_LOG(ERROR) << "GetSecretsKernel iteration invalid. servertime is " << iter_num;
    MS_LOG(ERROR) << "GetSecretsKernel iteration invalid. clienttime is " << iter_client;
    cipher_mgr->BuildGetSecretsRsp(fbb, schema::ResponseCode_OutOfTime, iter_num, next_timestamp, 0);
    response = false;
    GenOutput(outputs, fbb->GetBufferPointer(), fbb->GetSize());
    return response;
  }

  response = cipher_mgr->GetSecrets(get_secrets_req, fbb, next_timestamp);
  if (response) {
    Counter::GetInstance().ReportCount(name_, get_secrets_req->fl_id()->str());
  }
  GenOutput(outputs, fbb->GetBufferPointer(), fbb->GetSize());
  return response;
}

bool GetSecretsKernel::Reset() {
  MS_LOG(INFO) << "get secrets kernel reset!";
  if (nullptr != cipher_mgr) {
    cipher_mgr->ClearShareSecrets();
  }
  Counter::GetInstance().ResetCount(name_);
  StopTimer();
  return true;
}

REG_ROUND_KERNEL(getSecrets, GetSecretsKernel)

}  // namespace ps
}  // namespace mindspore
