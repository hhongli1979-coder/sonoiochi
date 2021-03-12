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

#include "ps/server/kernel/round/reconstruct_secrets_kernel.h"

namespace mindspore {
namespace ps {
bool ReconstructSecretsKernel::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                      const std::vector<AddressPtr> &outputs) {
  std::shared_ptr<FBBuilder> fbb = std::make_shared<FBBuilder>();
  bool response = true;
  size_t iter_num = kernel_context().curr_iter_num();
  size_t total_duration = kernel_context().value<size_t>(kCtxTotalTimeoutDuration);
  MS_LOG(INFO) << "Iteration number is " << iter_num << ", total duration is " << total_duration;

  // todo: put need_client_num
  bool has_need_clients_num = kernel_context().has_value("client_num");
  if (has_need_clients_num)
    MS_LOG(INFO) << "kernel context has value client_num " << has_need_clients_num;
  else {
    MS_LOG(INFO) << "Put value client_num to kernel context";
    size_t t = 3;
    kernel_context().put_value("client_num", t);
  }

  if (inputs.size() != 1) {
    MS_LOG(ERROR) << "ReconstructSecretsKernel needs 1 input, but got " << inputs.size();
    cipher_mgr->BuildReconstructSecretsRsp(fbb, ResponseCode_SystemError,
                                           "ReconstructSecretsKernel input num not match.", iter_num,
                                           std::to_string(CURRENT_TIME_MILLI.count()));
    response = false;
  } else if (outputs.size() != 1) {
    MS_LOG(ERROR) << "ReconstructSecretsKernel  needs 1 output, but got " << outputs.size();
    cipher_mgr->BuildReconstructSecretsRsp(fbb, ResponseCode_SystemError,
                                           "ReconstructSecretsKernel output num not match.", iter_num,
                                           std::to_string(CURRENT_TIME_MILLI.count()));
    response = false;
  } else {
    void *req_data = inputs[0]->addr;
    const SendReconstructSecret *reconstruct_secret_req = flatbuffers::GetRoot<SendReconstructSecret>(req_data);

    auto need_clients_num = kernel_context().value<size_t>("client_num");
    MS_LOG(INFO) << "need_client_num: " << need_clients_num;
    bool has_clients_list = kernel_context().has_value("clients_list");  //(kCtxUpdateModelClientList);
    if (has_clients_list) {
      std::vector<std::string> clients_list =
        kernel_context().value<std::vector<std::string>>("clients_list");  //(kCtxUpdateModelClientList);
      response = cipher_mgr->ReconstructSecrets(iter_num, std::to_string(CURRENT_TIME_MILLI.count()),
                                                reconstruct_secret_req, fbb, clients_list);
    } else {
      MS_LOG(INFO) << "Put clients_list to kernel context";
    }
  }
  size_t cur_clients_num = cipher_mgr->getReconstructSecretsNum();
  GenOutput(outputs, fbb->GetBufferPointer(), fbb->GetSize());
  MS_LOG(INFO) << "cur_client_num: " << cur_clients_num;
  //  if (cur_clients_num >= need_clients_num){
  //    StopTimer();
  //    MS_LOG(INFO) << "stop timer ";
  //  }
  return response;
}

bool ReconstructSecretsKernel::Reset() {
  MS_LOG(INFO) << "reconstruct secrets kernel reset!";
  // if (cipher_mgr != nullptr) {
  //   cipher_mgr->clearReconstructSecrets();
  // }

  return true;
}

REG_ROUND_KERNEL(reconstructSecrets, ReconstructSecretsKernel)
}  // namespace ps
}  // namespace mindspore
