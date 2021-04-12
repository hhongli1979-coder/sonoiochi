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

#include "ps/server/kernel/round/start_fl_job_kernel.h"
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "mindarmour/secure_protocol/secret_sharing.h"

namespace mindspore {
namespace ps {
void StartFLJobKernel::Init(size_t) {
  if (kernel_context().has_value(kCtxTotalTimeoutDuration)) {
    iter_duration_ = kernel_context().value<size_t>(kCtxTotalTimeoutDuration);
  }
  train_engine_ = &TrainEngine::GetInstance();
  MS_EXCEPTION_IF_NULL(train_engine_);
  if (!train_engine_->IsInited()) {
    MS_LOG(EXCEPTION) << "Train engine must be initialized in server pipeline.";
    return;
  }

  ClusterStoredValue devices_metas;
  MetaStorage::GetInstance().RegisterValue(kCtxDeviceMetas, devices_metas);
  return;
}

bool StartFLJobKernel::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                              const std::vector<AddressPtr> &outputs) {
  MS_LOG(INFO) << "Launching StartFLJobKernel kernel.";
  if (inputs.size() != 1 || outputs.size() != 1) {
    MS_LOG(ERROR) << "inputs or outputs size is invalid.";
    return false;
  }
  void *req_data = inputs[0]->addr;
  std::shared_ptr<FBBuilder> fbb = std::make_shared<FBBuilder>();
  if (fbb == nullptr || req_data == nullptr) {
    MS_LOG(ERROR) << "FBBuilder builder or req_data is nullptr.";
    return false;
  }

  if (JudgeStartFLJobCntIsEnough(fbb)) {
    GenOutput(outputs, fbb->GetBufferPointer(), fbb->GetSize());
    return false;
  }

  const schema::RequestFLJob *start_fl_job_req = flatbuffers::GetRoot<schema::RequestFLJob>(req_data);
  DeviceMeta device_meta = CreateDeviceMeta(start_fl_job_req);
  if (!JudgeFLJobCond(fbb, device_meta)) {
    GenOutput(outputs, fbb->GetBufferPointer(), fbb->GetSize());
    return false;
  }
  // If calling ReportCount before JudgeFLJobCond, the result will be inconsistent if the device is not selected.
  if (!ReportStartFLJobCnt(fbb, start_fl_job_req)) {
    GenOutput(outputs, fbb->GetBufferPointer(), fbb->GetSize());
    return false;
  }

  StartFLJob(fbb, device_meta);
  GenOutput(outputs, fbb->GetBufferPointer(), fbb->GetSize());
  return true;
}

bool StartFLJobKernel::Reset() {
  MS_LOG(INFO) << "Starting fl job kernel reset!";
  Counter::GetInstance().ResetCount(name_);
  StopTimer();
  MetaStorage::GetInstance().ResetValue(kCtxDeviceMetas);
  return true;
}

bool StartFLJobKernel::JudgeStartFLJobCntIsEnough(std::shared_ptr<FBBuilder> fbb) {
  if (Counter::GetInstance().IsCountEnough(name_)) {
    reason_ = "Current amount for startFLJob is enough. Please startFLJob later.";
    BuildStartFLJobRsp(fbb, schema::ResponseCode_OutOfTime, reason_, false,
                       std::to_string(CURRENT_TIME_MILLI.count() + iter_duration_));
    MS_LOG(ERROR) << reason_;
    return true;
  }
  return false;
}

DeviceMeta StartFLJobKernel::CreateDeviceMeta(const schema::RequestFLJob *start_fl_job_req) {
  std::string fl_name = start_fl_job_req->fl_name()->str();
  std::string fl_id = start_fl_job_req->fl_id()->str();
  int data_size = start_fl_job_req->data_size();
  MS_LOG(INFO) << "DeviceMeta fl_name:" << fl_name << ", fl_id:" << fl_id << ", data_size:" << data_size;

  DeviceMeta device_meta;
  device_meta.set_fl_name(fl_name);
  device_meta.set_fl_id(fl_id);
  device_meta.set_data_size(data_size);
  return device_meta;
}

bool StartFLJobKernel::JudgeFLJobCond(std::shared_ptr<FBBuilder> fbb, const DeviceMeta &device_meta) {
  bool ret = true;
  if (device_meta.data_size() < 32) {
    reason_ = "FL job data size is not enough.";
    ret = false;
  }
  if (!ret) {
    BuildStartFLJobRsp(fbb, schema::ResponseCode_NotSelected, reason_, false,
                       std::to_string(CURRENT_TIME_MILLI.count() + iter_duration_));
    MS_LOG(ERROR) << reason_;
  }
  return ret;
}

bool StartFLJobKernel::ReportStartFLJobCnt(std::shared_ptr<FBBuilder> fbb,
                                           const schema::RequestFLJob *start_fl_job_req) {
  if (!Counter::GetInstance().ReportCount(name_, start_fl_job_req->fl_id()->str())) {
    reason_ = "startFLJob reporting count failed.";
    BuildStartFLJobRsp(fbb, schema::ResponseCode_OutOfTime, reason_, false,
                       std::to_string(CURRENT_TIME_MILLI.count() + iter_duration_));
    MS_LOG(ERROR) << reason_;
    return false;
  }
  return true;
}

bool StartFLJobKernel::StartFLJob(std::shared_ptr<FBBuilder> fbb, const DeviceMeta &device_meta) {
  ClusterTransValue comm_value;
  comm_value.set_name(kCtxDeviceMetas);
  *comm_value.mutable_device_meta() = device_meta;
  MetaStorage::GetInstance().UpdateValue(comm_value);

  std::map<std::string, AddressPtr> feature_maps = train_engine_->GetModel();
  BuildStartFLJobRsp(fbb, schema::ResponseCode_SUCCEED, "success", true,
                     std::to_string(CURRENT_TIME_MILLI.count() + iter_duration_), feature_maps);
  return true;
}

void StartFLJobKernel::BuildStartFLJobRsp(std::shared_ptr<FBBuilder> fbb, const schema::ResponseCode retcode,
                                          const std::string &reason, const bool is_selected,
                                          const std::string &next_req_time,
                                          std::map<std::string, AddressPtr> feature_maps) {
  auto fbs_reason = fbb->CreateString(reason);
  auto fbs_next_req_time = fbb->CreateString(next_req_time);
  auto fbs_fl_name = fbb->CreateString(PSContext::instance()->fl_name());

  mindarmour::CipherPublicPara *param = mindarmour::CipherMgr::GetInstance().GetPublicParams();
  auto prime = fbb->CreateVector(param->prime, PRIME_MAX_LEN);
  auto p = fbb->CreateVector(param->p, SECRET_MAX_LEN);
  int32_t t = param->t;
  int32_t g = param->g;
  float dp_eps = param->dp_eps;
  float dp_delta = param->dp_delta;
  float dp_norm_clip = param->dp_norm_clip;
  auto encrypt_type = fbb->CreateString(param->encrypt_type);

  auto cipher_public_params =
    schema::CreateCipherPublicParams(*fbb.get(), t, p, g, prime, dp_eps, dp_delta, dp_norm_clip, encrypt_type);
  schema::FLPlanBuilder fl_plan_builder(*(fbb.get()));
  fl_plan_builder.add_fl_name(fbs_fl_name);
  fl_plan_builder.add_iterations(PSContext::instance()->iteration_num());
  fl_plan_builder.add_epochs(PSContext::instance()->epoch_num());
  fl_plan_builder.add_mini_batch(PSContext::instance()->batch_size());
  fl_plan_builder.add_cipher(cipher_public_params);
  auto fbs_fl_plan = fl_plan_builder.Finish();

  std::vector<flatbuffers::Offset<schema::FeatureMap>> fbs_feature_maps;
  for (auto feature_map : feature_maps) {
    auto fbs_weight_fullname = fbb->CreateString(feature_map.first);
    auto fbs_weight_data =
      fbb->CreateVector(reinterpret_cast<float *>(feature_map.second->addr), feature_map.second->size / sizeof(float));
    auto fbs_feature_map = schema::CreateFeatureMap(*(fbb.get()), fbs_weight_fullname, fbs_weight_data);
    fbs_feature_maps.push_back(fbs_feature_map);
  }
  auto fbs_feature_maps_vector = fbb->CreateVector(fbs_feature_maps);

  schema::ResponseFLJobBuilder rsp_fl_job_builder(*(fbb.get()));
  rsp_fl_job_builder.add_retcode(retcode);
  rsp_fl_job_builder.add_reason(fbs_reason);
  rsp_fl_job_builder.add_iteration(kernel_context().curr_iter_num());
  rsp_fl_job_builder.add_is_selected(is_selected);
  rsp_fl_job_builder.add_next_req_time(fbs_next_req_time);
  rsp_fl_job_builder.add_fl_plan_config(fbs_fl_plan);
  rsp_fl_job_builder.add_feature_map(fbs_feature_maps_vector);
  auto rsp_fl_job = rsp_fl_job_builder.Finish();
  fbb->Finish(rsp_fl_job);
  return;
}

REG_ROUND_KERNEL(startFLJob, StartFLJobKernel)
}  // namespace ps
}  // namespace mindspore
