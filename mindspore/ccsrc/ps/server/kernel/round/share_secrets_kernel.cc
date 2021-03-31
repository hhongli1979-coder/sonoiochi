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

#include "ps/server/kernel/round/share_secrets_kernel.h"
#include <vector>
#include <memory>
#include "mindarmour/cipher/cipher_mgr.h"
namespace mindspore {
namespace ps {
void ShareSecretsKernel::Init(size_t required_cnt) { cipher_mgr = &mindarmour::CipherMgr::GetInstance(); }

bool ShareSecretsKernel::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                const std::vector<AddressPtr> &outputs) {
  bool response = true;
  std::shared_ptr<FBBuilder> fbb = std::make_shared<FBBuilder>();

  size_t iter_num = kernel_context().curr_iter_num();
  if (inputs.size() != 1) {
    MS_LOG(ERROR) << "ShareSecretsKernel needs 1 input,but got " << inputs.size();
    cipher_mgr->BuildShareSecretsRsp(fbb, schema::ResponseCode_SystemError, "ShareSecretsKernel input num not match",
                                     std::to_string(CURRENT_TIME_MILLI.count()), iter_num);
    response = false;
    GenOutput(outputs, fbb->GetBufferPointer(), fbb->GetSize());
    return response;
  }
  if (outputs.size() != 1) {
    MS_LOG(ERROR) << "ShareSecretsKernel needs 1 output,but got " << outputs.size();
    cipher_mgr->BuildShareSecretsRsp(fbb, schema::ResponseCode_SystemError, "ShareSecretsKernel output num not match",
                                     std::to_string(CURRENT_TIME_MILLI.count()), iter_num);
    response = false;
    GenOutput(outputs, fbb->GetBufferPointer(), fbb->GetSize());
    return response;
  }

  if (Counter::GetInstance().IsCountEnough(name_)) {
    MS_LOG(ERROR) << "Current amount for ShareSecretsKernel is enough.";
    cipher_mgr->BuildShareSecretsRsp(fbb, schema::ResponseCode_OutOfTime,
                                     "Current amount for ShareSecretsKernel is enough.",
                                     std::to_string(CURRENT_TIME_MILLI.count()), iter_num);
    GenOutput(outputs, fbb->GetBufferPointer(), fbb->GetSize());
    return false;
  }

  void *req_data = inputs[0]->addr;
  const schema::RequestShareSecrets *share_secrets_req = flatbuffers::GetRoot<schema::RequestShareSecrets>(req_data);
  size_t iter_client = (size_t)share_secrets_req->iteration();
  if (iter_num != iter_client) {
    MS_LOG(ERROR) << "ShareSecretsKernel iteration invalid. servertime is " << iter_num;
    MS_LOG(ERROR) << "ShareSecretsKernel iteration invalid. client is " << iter_client;
    cipher_mgr->BuildShareSecretsRsp(fbb, schema::ResponseCode_OutOfTime, "ShareSecretsKernel iteration invalid",
                                     std::to_string(CURRENT_TIME_MILLI.count()), iter_num);
    response = false;
    GenOutput(outputs, fbb->GetBufferPointer(), fbb->GetSize());
    return response;
  }

  response = cipher_mgr->ShareSecrets(iter_num, share_secrets_req, fbb, std::to_string(CURRENT_TIME_MILLI.count()));
  if (response) {
    Counter::GetInstance().ReportCount(name_, share_secrets_req->fl_id()->str());
  }

  GenOutput(outputs, fbb->GetBufferPointer(), fbb->GetSize());
  return response;
}

bool ShareSecretsKernel::Reset() {  // todo
  MS_LOG(INFO) << "share secrets kernel reset!";
  Counter::GetInstance().ResetCount(name_);
  StopTimer();
  return true;
}

REG_ROUND_KERNEL(shareSecrets, ShareSecretsKernel)

}  // namespace ps
}  // namespace mindspore
