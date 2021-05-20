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

#include "ps/server/kernel/round/upload_weights_by_keys_kernel.h"

namespace mindspore {
namespace ps {
namespace server {
namespace kernel {
void UploadWeightsByKeysKernel::InitKernel(size_t) {
  executor_ = &Executor::GetInstance();
  MS_EXCEPTION_IF_NULL(executor_);
  if (!executor_->initialized()) {
    MS_LOG(EXCEPTION) << "Executor must be initialized in server pipeline.";
    return;
  }
  local_rank_ = DistributedCountService::GetInstance().local_rank();
}

bool UploadWeightsByKeysKernel::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                       const std::vector<AddressPtr> &outputs) {
  MS_LOG(INFO) << "Launching UploadWeightsByKeysKernel kernel.";
  void *req_data = inputs[0]->addr;
  std::shared_ptr<FBBuilder> fbb = std::make_shared<FBBuilder>();
  if (fbb == nullptr || req_data == nullptr) {
    MS_LOG(ERROR) << "FBBuilder builder or req_data is nullptr.";
    return false;
  }

  const schema::RequestUploadWeightsByKeys *upload_weights_by_keys_req =
    flatbuffers::GetRoot<schema::RequestUploadWeightsByKeys>(req_data);
  if (upload_weights_by_keys_req == nullptr) {
    std::string reason = "Building flatbuffers schema failed for RequestUploadWeightsByKeys";
    BuildUploadWeightsByKeysRsp(fbb, schema::ResponseCode_RequestError, reason);
    GenerateOutput(outputs, fbb->GetBufferPointer(), fbb->GetSize());
    return false;
  }

  UploadWeightsByKeys(fbb, upload_weights_by_keys_req);
  GenerateOutput(outputs, fbb->GetBufferPointer(), fbb->GetSize());
  return true;
}

bool UploadWeightsByKeysKernel::Reset() {
  MS_LOG(INFO) << "UploadWeightsByKeysKernel reset!";
  StopTimer();
  DistributedCountService::GetInstance().ResetCounter(name_);
  return true;
}

void UploadWeightsByKeysKernel::OnLastCountEvent(const std::shared_ptr<core::MessageHandler> &) {
  if (PSContext::instance()->resetter_round() == ResetterRound::kUploadWeightsByKeys) {
    FinishIteration();
  }
  return;
}

void UploadWeightsByKeysKernel::UploadWeightsByKeys(
  std::shared_ptr<FBBuilder> fbb, const schema::RequestUploadWeightsByKeys *upload_weights_by_keys_req) {
  if (fbb == nullptr || upload_weights_by_keys_req == nullptr) {
    return;
  }
  size_t iteration = static_cast<size_t>(upload_weights_by_keys_req->iteration());
  if (iteration != LocalMetaStore::GetInstance().curr_iter_num()) {
    std::string reason = "UploadWeightsByKeys iteration number is invalid:" + std::to_string(iteration) +
                         ", current iteration:" + std::to_string(LocalMetaStore::GetInstance().curr_iter_num());
    BuildUploadWeightsByKeysRsp(fbb, schema::ResponseCode_OutOfTime, reason);
    MS_LOG(ERROR) << reason;
    return;
  }

  std::map<std::string, Address> upload_feature_map = ParseFeatureMap(upload_weights_by_keys_req);
  if (upload_feature_map.empty()) {
    std::string reason = "UploadWeightsByKeys overwrite feature_map is empty.";
    BuildUploadWeightsByKeysRsp(fbb, schema::ResponseCode_RequestError, reason);
    MS_LOG(ERROR) << reason;
    return;
  }

  if (!executor_->HandleUploadWeightsByKeys(upload_feature_map)) {
    std::string reason = "OverwriteWeights failed.";
    BuildUploadWeightsByKeysRsp(fbb, schema::ResponseCode_SystemError, reason);
    MS_LOG(ERROR) << reason;
    return;
  }

  DistributedCountService::GetInstance().Count(name_, std::to_string(local_rank_));
  BuildUploadWeightsByKeysRsp(fbb, schema::ResponseCode_SUCCEED, "UploadWeightsByKeys succeed.");
  return;
}

std::map<std::string, Address> UploadWeightsByKeysKernel::ParseFeatureMap(
  const schema::RequestUploadWeightsByKeys *upload_weights_by_keys_req) {
  RETURN_IF_NULL(upload_weights_by_keys_req, {});
  std::map<std::string, Address> upload_feature_map;
  auto fbs_feature_map = upload_weights_by_keys_req->feature_map();
  for (size_t i = 0; i < fbs_feature_map->size(); i++) {
    std::string weight_full_name = fbs_feature_map->Get(i)->weight_fullname()->str();
    float *weight_data = const_cast<float *>(fbs_feature_map->Get(i)->data()->data());
    size_t weight_size = fbs_feature_map->Get(i)->data()->size() * sizeof(float);
    upload_feature_map[weight_full_name] = {weight_data, weight_size};
  }
  return upload_feature_map;
}

void UploadWeightsByKeysKernel::BuildUploadWeightsByKeysRsp(std::shared_ptr<FBBuilder> fbb,
                                                            const schema::ResponseCode retcode,
                                                            const std::string &reason) {
  auto fbs_reason = fbb->CreateString(reason);
  schema::ResponseUploadWeightsByKeysBuilder rsp_upload_weights_by_keys_builder(*(fbb.get()));
  rsp_upload_weights_by_keys_builder.add_retcode(retcode);
  rsp_upload_weights_by_keys_builder.add_reason(fbs_reason);
  auto rsp_upload_weights_by_keys = rsp_upload_weights_by_keys_builder.Finish();
  fbb->Finish(rsp_upload_weights_by_keys);
  return;
}

REG_ROUND_KERNEL(uploadWeightsByKeys, UploadWeightsByKeysKernel)
}  // namespace kernel
}  // namespace server
}  // namespace ps
}  // namespace mindspore
