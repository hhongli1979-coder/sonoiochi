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

#include "ps/server/kernel/round/get_model_kernel.h"
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "ps/server/model_storage.h"

namespace mindspore {
namespace ps {
void GetModelKernel::Init(size_t) {
  if (kernel_context().has_value(kCtxTotalTimeoutDuration)) {
    iter_duration_ = kernel_context().value<size_t>(kCtxTotalTimeoutDuration);
  }
  train_engine_ = &TrainEngine::GetInstance();
  MS_EXCEPTION_IF_NULL(train_engine_);
  if (!train_engine_->IsInited()) {
    MS_LOG(EXCEPTION) << "Train engine must be initialized in server pipeline.";
    return;
  }
}

bool GetModelKernel::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                            const std::vector<AddressPtr> &outputs) {
  MS_LOG(INFO) << "Launching GetModelKernel kernel.";
  void *req_data = inputs[0]->addr;
  std::shared_ptr<FBBuilder> fbb = std::make_shared<FBBuilder>();
  if (fbb == nullptr || req_data == nullptr) {
    MS_LOG(ERROR) << "FBBuilder builder or req_data is nullptr.";
    return false;
  }
  const schema::RequestGetModel *get_model_req = flatbuffers::GetRoot<schema::RequestGetModel>(req_data);
  (void)GetModel(get_model_req, fbb);
  GenOutput(outputs, fbb->GetBufferPointer(), fbb->GetSize());
  return true;
}

bool GetModelKernel::Reset() {
  MS_LOG(INFO) << "Get model kernel reset!";
  StopTimer();
  return true;
}

bool GetModelKernel::GetModel(const schema::RequestGetModel *get_model_req, std::shared_ptr<FBBuilder> fbb) {
  std::map<std::string, AddressPtr> feature_maps;
  size_t current_iter = kernel_context().curr_iter_num();
  size_t get_model_iter = static_cast<size_t>(get_model_req->iteration());
  auto iter_to_model = ModelStorage::GetInstance().iter_to_model();
  size_t latest_iter_num = iter_to_model.rbegin()->first;

  if ((current_iter == get_model_iter && latest_iter_num != current_iter) || current_iter == get_model_iter - 1) {
    reason_ = "The model is not ready yet for iteration " + std::to_string(get_model_iter);
    BuildGetModelRsp(fbb, schema::ResponseCode_SucNotReady, reason_, current_iter, feature_maps,
                     std::to_string(CURRENT_TIME_MILLI.count() + iter_duration_));
    MS_LOG(WARNING) << reason_;
    return true;
  }

  if (iter_to_model.count(get_model_iter) == 0) {
    reason_ = "The iteration of GetModel request" + std::to_string(get_model_iter) +
              " is invalid. Current iteration is " + std::to_string(current_iter);
    BuildGetModelRsp(fbb, schema::ResponseCode_RequestError, reason_, current_iter, feature_maps,
                     std::to_string(CURRENT_TIME_MILLI.count() + iter_duration_));
    MS_LOG(ERROR) << reason_;
    return true;
  }

  feature_maps = ModelStorage::GetInstance().GetModelByIterNum(get_model_iter);
  BuildGetModelRsp(fbb, schema::ResponseCode_SUCCEED,
                   "Get model for iteration " + std::to_string(get_model_iter) + " success.", current_iter,
                   feature_maps, std::to_string(CURRENT_TIME_MILLI.count() + iter_duration_));
  return true;
}

void GetModelKernel::BuildGetModelRsp(std::shared_ptr<FBBuilder> fbb, const schema::ResponseCode retcode,
                                      const std::string &reason, const size_t iter,
                                      const std::map<std::string, AddressPtr> &feature_maps,
                                      const std::string &timestamp) {
  auto fbs_reason = fbb->CreateString(reason);
  auto fbs_timestamp = fbb->CreateString(timestamp);
  std::vector<flatbuffers::Offset<schema::FeatureMap>> fbs_feature_maps;
  for (auto feature_map : feature_maps) {
    auto fbs_weight_fullname = fbb->CreateString(feature_map.first);
    auto fbs_weight_data =
      fbb->CreateVector(reinterpret_cast<float *>(feature_map.second->addr), feature_map.second->size / sizeof(float));
    auto fbs_feature_map = schema::CreateFeatureMap(*(fbb.get()), fbs_weight_fullname, fbs_weight_data);
    fbs_feature_maps.push_back(fbs_feature_map);
  }
  auto fbs_feature_maps_vector = fbb->CreateVector(fbs_feature_maps);

  schema::ResponseGetModelBuilder rsp_get_model_builder(*(fbb.get()));
  rsp_get_model_builder.add_retcode(retcode);
  rsp_get_model_builder.add_reason(fbs_reason);
  rsp_get_model_builder.add_iteration(static_cast<int>(iter));
  rsp_get_model_builder.add_feature_map(fbs_feature_maps_vector);
  rsp_get_model_builder.add_timestamp(fbs_timestamp);
  auto rsp_get_model = rsp_get_model_builder.Finish();
  fbb->Finish(rsp_get_model);
  return;
}

REG_ROUND_KERNEL(getModel, GetModelKernel)
}  // namespace ps
}  // namespace mindspore
