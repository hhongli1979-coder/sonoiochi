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

#include <map>
#include <memory>
#include <string>
#include <vector>
#include "ps/server/kernel/round/update_model_kernel.h"

namespace mindspore {
namespace ps {
void UpdateModelKernel::Init(size_t threshold) {
  if (kernel_context().has_value(kCtxTotalTimeoutDuration)) {
    iter_duration_ = kernel_context().value<size_t>(kCtxTotalTimeoutDuration);
  }
  train_engine_ = &TrainEngine::GetInstance();
  MS_EXCEPTION_IF_NULL(train_engine_);
  if (!train_engine_->IsInited()) {
    MS_LOG(EXCEPTION) << "Train engine must be initialized in server pipeline.";
    return;
  }

  ClusterStoredValue client_list;
  MetaStorage::GetInstance().RegisterValue(kCtxUpdateModelClientList, client_list);
  kernel_context().put_value(kCtxUpdateModelThld, threshold);

  barrier_ = std::bind(&UpdateModelKernel::Barrier, this);
  ElasticScaling::GetInstance().RegisterBarrier(name_, barrier_);
}

bool UpdateModelKernel::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                               const std::vector<AddressPtr> &outputs) {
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

  if (IsInScalingProcess()) {
    BuildUpdateModelRsp(fbb, schema::ResponseCode_SucNotReady,
                        "Server UpdateModelKernel is in the elastic scaling process.",
                        std::to_string(CURRENT_TIME_MILLI.count() + iter_duration_));
    GenOutput(outputs, fbb->GetBufferPointer(), fbb->GetSize());
    return false;
  }

  MS_LOG(INFO) << "Launching UpdateModelKernel kernel.";
  if (!JudgeUpdateModelCntIsEnough(fbb)) {
    GenOutput(outputs, fbb->GetBufferPointer(), fbb->GetSize());
    return false;
  }
  const schema::RequestUpdateModel *update_model_req = flatbuffers::GetRoot<schema::RequestUpdateModel>(req_data);
  bool ret = UpdateModel(update_model_req, fbb);
  if (ret) {
    if (!ReportUpdateModelCnt(fbb, update_model_req)) {
      GenOutput(outputs, fbb->GetBufferPointer(), fbb->GetSize());
      return false;
    }
  }
  GenOutput(outputs, fbb->GetBufferPointer(), fbb->GetSize());
  return true;
}

bool UpdateModelKernel::Reset() {
  MS_LOG(INFO) << "Update model kernel reset!";
  StopTimer();
  Counter::GetInstance().ResetCount(name_);
  train_engine_->ResetAllAggrStatus();
  MetaStorage::GetInstance().ResetValue(kCtxUpdateModelClientList);
  size_t &total_data_size = kernel_context().mutable_value<size_t>(kCtxFedAvgTotalDataSize);
  total_data_size = 0;
  return true;
}

void UpdateModelKernel::OnLastCnt(std::shared_ptr<MessageHandler>) {
  while (!train_engine_->IsAllWeightAggrDone()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }

  size_t total_data_size = kernel_context().value<size_t>(kCtxFedAvgTotalDataSize);
  MS_LOG(INFO) << "Total data size for iteration " << kernel_context().curr_iter_num() << " is " << total_data_size;

  if (!PSContext::instance()->fl_secure_enable()) {
    FinishIter();
  } else {
    train_engine_->Unmask();
  }
}

bool UpdateModelKernel::JudgeUpdateModelCntIsEnough(std::shared_ptr<FBBuilder> fbb) {
  if (Counter::GetInstance().IsCountEnough(name_)) {
    reason_ = "Current amount for updateModel is enough.";
    BuildUpdateModelRsp(fbb, schema::ResponseCode_OutOfTime, reason_,
                        std::to_string(CURRENT_TIME_MILLI.count() + iter_duration_));
    MS_LOG(ERROR) << reason_;
    return false;
  }
  return true;
}

bool UpdateModelKernel::UpdateModel(const schema::RequestUpdateModel *update_model_req,
                                    std::shared_ptr<FBBuilder> fbb) {
  size_t iteration = static_cast<size_t>(update_model_req->iteration());
  if (iteration != kernel_context().curr_iter_num()) {
    reason_ = "UpdateModel iteration number is invalid:" + std::to_string(iteration) +
              ", current iteration:" + std::to_string(kernel_context().curr_iter_num());
    BuildUpdateModelRsp(fbb, schema::ResponseCode_OutOfTime, reason_,
                        std::to_string(CURRENT_TIME_MILLI.count() + iter_duration_));
    MS_LOG(ERROR) << reason_;
    return false;
  }

  ClusterStoredValue device_metas = MetaStorage::GetInstance().GetValue(kCtxDeviceMetas);
  FLIdToDeviceMeta fl_id_to_meta = device_metas.device_metas();
  std::string update_model_fl_id = update_model_req->fl_id()->str();
  if (fl_id_to_meta.fl_id_to_meta().count(update_model_fl_id) == 0) {
    reason_ = "devices_meta for " + update_model_fl_id + " is not set.";
    BuildUpdateModelRsp(fbb, schema::ResponseCode_OutOfTime, reason_,
                        std::to_string(CURRENT_TIME_MILLI.count() + iter_duration_));
    MS_LOG(ERROR) << reason_;
    return false;
  }

  size_t data_size = fl_id_to_meta.fl_id_to_meta().at(update_model_fl_id).data_size();
  auto feature_map = ParseFeatureMap(update_model_req);
  for (auto weight : feature_map) {
    weight.second["new_data_size"].input_addr = &data_size;
    weight.second["new_data_size"].input_size = sizeof(size_t);
    train_engine_->HandleUpdateModelMsg(weight.first, weight.second);
  }

  FLId fl_id;
  fl_id.set_fl_id(update_model_fl_id);
  ClusterTransValue comm_value;
  comm_value.set_name(kCtxUpdateModelClientList);
  *comm_value.mutable_fl_id() = fl_id;
  MetaStorage::GetInstance().UpdateValue(comm_value);

  BuildUpdateModelRsp(fbb, schema::ResponseCode_SucNotReady, "success not ready",
                      std::to_string(CURRENT_TIME_MILLI.count() + iter_duration_));
  return true;
}

std::map<std::string, PushInputs> UpdateModelKernel::ParseFeatureMap(
  const schema::RequestUpdateModel *update_model_req) {
  RETURN_IF_NULL(update_model_req, {});
  std::map<std::string, PushInputs> feature_map;
  auto fbs_feature_map = update_model_req->feature_map();
  for (size_t i = 0; i < fbs_feature_map->size(); i++) {
    std::string weight_full_name = fbs_feature_map->Get(i)->weight_fullname()->str();
    float *weight_data = const_cast<float *>(fbs_feature_map->Get(i)->data()->data());
    size_t weight_size = fbs_feature_map->Get(i)->data()->size() * sizeof(float);
    PushInputs push_params;
    push_params["new_weight"].input_addr = weight_data;
    push_params["new_weight"].input_size = weight_size;
    feature_map[weight_full_name] = push_params;
  }
  return feature_map;
}

bool UpdateModelKernel::ReportUpdateModelCnt(std::shared_ptr<FBBuilder> fbb,
                                             const schema::RequestUpdateModel *update_model_req) {
  if (!Counter::GetInstance().ReportCount(name_, update_model_req->fl_id()->str())) {
    reason_ = "UpdateModel reporting count failed.";
    BuildUpdateModelRsp(fbb, schema::ResponseCode_OutOfTime, reason_,
                        std::to_string(CURRENT_TIME_MILLI.count() + iter_duration_));
    MS_LOG(ERROR) << reason_;
    return false;
  }
  return true;
}

void UpdateModelKernel::BuildUpdateModelRsp(std::shared_ptr<FBBuilder> fbb, const schema::ResponseCode retcode,
                                            const std::string &reason, const std::string &next_req_time) {
  auto fbs_reason = fbb->CreateString(reason);
  auto fbs_next_req_time = fbb->CreateString(next_req_time);

  schema::ResponseUpdateModelBuilder rsp_update_model_builder(*(fbb.get()));
  rsp_update_model_builder.add_retcode(retcode);
  rsp_update_model_builder.add_reason(fbs_reason);
  rsp_update_model_builder.add_next_req_time(fbs_next_req_time);
  auto rsp_update_model = rsp_update_model_builder.Finish();
  fbb->Finish(rsp_update_model);
  return;
}

void UpdateModelKernel::Barrier() {
  elastic_scaling_state_ = ElasticScalingState::kGettingReady;
  while (!train_engine_->IsAllWeightAggrDone()) {
    std::this_thread::yield();
  }
  elastic_scaling_state_ = ElasticScalingState::kReady;
  return;
}

REG_ROUND_KERNEL(updateModel, UpdateModelKernel)
}  // namespace ps
}  // namespace mindspore
