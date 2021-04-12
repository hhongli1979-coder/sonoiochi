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
#include <string>
#include <vector>
#include <memory>

namespace mindspore {
namespace ps {
void ReconstructSecretsKernel::Init(size_t required_cnt) {
  cipher_mgr_ = &mindarmour::CipherMgr::GetInstance();
  auto last_cnt_handler = [&](std::shared_ptr<core::MessageHandler>) {
    MS_LOG(INFO) << "start FinishIter";
    FinishIter();
    MS_LOG(INFO) << "end FinishIter";
    return;
  };
  auto first_cnt_handler = [&](std::shared_ptr<core::MessageHandler>) { return; };
  name_unmask_ = "UnMaskKernel";
  Counter::GetInstance().RegisterCounter(name_unmask_, PSContext::instance()->initial_server_num(),
                                         {first_cnt_handler, last_cnt_handler});
}

bool ReconstructSecretsKernel::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                      const std::vector<AddressPtr> &outputs) {
  std::shared_ptr<FBBuilder> fbb = std::make_shared<FBBuilder>();
  bool response = true;
  size_t iter_num = kernel_context().curr_iter_num();
  size_t total_duration = kernel_context().value<size_t>(kCtxTotalTimeoutDuration);
  MS_LOG(INFO) << "Iteration number is " << iter_num << ", total duration is " << total_duration;

  if (inputs.size() != 1) {
    MS_LOG(ERROR) << "ReconstructSecretsKernel needs 1 input, but got " << inputs.size();
    cipher_mgr_->BuildReconstructSecretsRsp(fbb, schema::ResponseCode_SystemError,
                                            "ReconstructSecretsKernel input num not match.", iter_num,
                                            std::to_string(CURRENT_TIME_MILLI.count()));
    response = false;
  } else if (outputs.size() != 1) {
    MS_LOG(ERROR) << "ReconstructSecretsKernel  needs 1 output, but got " << outputs.size();
    cipher_mgr_->BuildReconstructSecretsRsp(fbb, schema::ResponseCode_SystemError,
                                            "ReconstructSecretsKernel output num not match.", iter_num,
                                            std::to_string(CURRENT_TIME_MILLI.count()));
    response = false;
  } else {
    if (Counter::GetInstance().IsCountEnough(name_)) {
      MS_LOG(ERROR) << "Current amount for ReconstructSecretsKernel is enough.";
      cipher_mgr_->BuildReconstructSecretsRsp(fbb, schema::ResponseCode_OutOfTime,
                                              "Current amount for ReconstructSecretsKernel is enough.", iter_num,
                                              std::to_string(CURRENT_TIME_MILLI.count()));
      GenOutput(outputs, fbb->GetBufferPointer(), fbb->GetSize());
      return false;
    }

    void *req_data = inputs[0]->addr;
    const schema::SendReconstructSecret *reconstruct_secret_req =
      flatbuffers::GetRoot<schema::SendReconstructSecret>(req_data);

    // get client list from memory server.
    std::vector<string> client_list;
    uint64_t update_model_client_num = 0;
    if (kernel_context().has_value(kCtxUpdateModelThld)) {
      update_model_client_num = kernel_context().value<uint64_t>(kCtxUpdateModelThld);
    } else {
      MS_LOG(ERROR) << "update_model_client_num is zero.";
      cipher_mgr_->BuildReconstructSecretsRsp(fbb, schema::ResponseCode_SystemError, "update_model_client_num is zero.",
                                              iter_num, std::to_string(CURRENT_TIME_MILLI.count()));
      GenOutput(outputs, fbb->GetBufferPointer(), fbb->GetSize());
      return false;
    }
    const ClusterStoredValue client_list_pb_out = MetaStorage::GetInstance().GetValue(kCtxUpdateModelClientList);

    const UpdateModelClientList &client_list_pb = client_list_pb_out.client_list();
    int client_list_actual_size = client_list_pb.fl_id_size();
    if (client_list_actual_size < 0) {
      client_list_actual_size = 0;
    }
    if (static_cast<uint64_t>(client_list_actual_size) < update_model_client_num) {
      MS_LOG(INFO) << "ReconstructSecretsKernel : client list is not ready " << inputs.size();
      cipher_mgr_->BuildReconstructSecretsRsp(fbb, schema::ResponseCode_SucNotReady,
                                              "ReconstructSecretsKernel : client list is not ready", iter_num,
                                              std::to_string(CURRENT_TIME_MILLI.count()));
      GenOutput(outputs, fbb->GetBufferPointer(), fbb->GetSize());
      return response;
    }
    for (int i = 0; i < client_list_pb.fl_id_size(); ++i) {
      client_list.push_back(client_list_pb.fl_id(i));
    }
    response = cipher_mgr_->ReconstructSecrets(iter_num, std::to_string(CURRENT_TIME_MILLI.count()),
                                               reconstruct_secret_req, fbb, client_list);
    if (response) {
      MS_LOG(INFO) << "start ReconstructSecretsKernel Success. fl_id : " << reconstruct_secret_req->fl_id()->str();
      Counter::GetInstance().ReportCount(name_, reconstruct_secret_req->fl_id()->str());
      MS_LOG(INFO) << "end ReconstructSecretsKernel Success. fl_id : " << reconstruct_secret_req->fl_id()->str();
    }
  }

  GenOutput(outputs, fbb->GetBufferPointer(), fbb->GetSize());
  return response;
}

void ReconstructSecretsKernel::OnLastCnt(std::shared_ptr<core::MessageHandler>) {
  MS_LOG(INFO) << "CIPHER all kernel reset!";
  if (PSContext::instance()->fl_secure_enable()) {
    while (!TrainEngine::GetInstance().IsAllWeightAggrDone()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    MS_LOG(INFO) << "start unmask";
    TrainEngine::GetInstance().Unmask();
    MS_LOG(INFO) << "end unmask";
    std::string worker_id = std::to_string(Counter::GetInstance().local_rank());
    Counter::GetInstance().ReportCount(name_unmask_, worker_id);
  }
}

bool ReconstructSecretsKernel::Reset() {
  MS_LOG(INFO) << "reconstruct secrets kernel reset!";
  Counter::GetInstance().ResetCount(name_);
  Counter::GetInstance().ResetCount(name_unmask_);
  StopTimer();
  if (cipher_mgr_ != nullptr) {
    cipher_mgr_->ClearReconstructSecrets();
  }

  return true;
}

REG_ROUND_KERNEL(reconstructSecrets, ReconstructSecretsKernel)
}  // namespace ps
}  // namespace mindspore
