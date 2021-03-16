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

#include "ps/server/kernel/round/async_update_model_kernel.h"
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace mindspore {
namespace ps {
void AsyncUpdateModelKernel::Init(size_t) {
  train_engine_ = &TrainEngine::GetInstance();
  MS_EXCEPTION_IF_NULL(train_engine_);
  if (!train_engine_->IsInited()) {
    MS_LOG(EXCEPTION) << "Train engine must be initialized in server pipeline.";
    return;
  }
}

bool AsyncUpdateModelKernel::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                    const std::vector<AddressPtr> &outputs) {
  MS_LOG(INFO) << "Launching AsyncUpdateModelKernel kernel.";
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

  const schema::RequestAsyncUpdateModel *async_update_model_req =
    flatbuffers::GetRoot<schema::RequestAsyncUpdateModel>(req_data);
  std::string fl_id = async_update_model_req->fl_id()->str();
  size_t data_size = async_update_model_req->data_size();
  size_t client_iteration = async_update_model_req->iteration();
  MS_LOG(INFO) << "AsyncUpdateModel fl_id:" << fl_id << ". Server iteration " << iteration_ << " and client iteration "
               << client_iteration;

  if (iteration_ < client_iteration) {
    reason_ = "Client iteration of AsyncUpdateModel " + std::to_string(client_iteration) +
              " is invalid. Server iteration is " + std::to_string(iteration_);
    BuildAsyncUpdateModelRsp(fbb, schema::ResponseCode_OutOfTime, reason_, iteration_);
    GenOutput(outputs, fbb->GetBufferPointer(), fbb->GetSize());
    return false;
  }

  auto feature_map = ParseFeatureMap(async_update_model_req);
  for (auto &weight : feature_map) {
    weight.second["new_data_size"].input_addr = &data_size;
    weight.second["new_data_size"].input_size = sizeof(size_t);
    weight.second["server_iteration"].input_addr = &iteration_;
    weight.second["server_iteration"].input_size = sizeof(size_t);
    weight.second["client_iteration"].input_addr = &client_iteration;
    weight.second["client_iteration"].input_size = sizeof(size_t);
  }
  train_engine_->HandleAsyncUpdateModelMsg(feature_map);

  BuildAsyncUpdateModelRsp(fbb, schema::ResponseCode_SUCCEED, "Async update model success.", iteration_);
  GenOutput(outputs, fbb->GetBufferPointer(), fbb->GetSize());

  std::unique_lock<std::mutex> lock(iteration_mtx_);
  iteration_++;
  kernel_context().set_curr_iter_num(iteration_);
  return true;
}

std::map<std::string, PushInputs> AsyncUpdateModelKernel::ParseFeatureMap(
  const schema::RequestAsyncUpdateModel *async_update_model_req) {
  RETURN_IF_NULL(async_update_model_req, {});
  std::map<std::string, PushInputs> feature_map;
  auto fbs_feature_map = async_update_model_req->feature_map();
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

void AsyncUpdateModelKernel::BuildAsyncUpdateModelRsp(std::shared_ptr<FBBuilder> fbb,
                                                      const schema::ResponseCode retcode, const std::string &reason,
                                                      size_t iteration) {
  auto fbs_reason = fbb->CreateString(reason);

  schema::ResponseAsyncUpdateModelBuilder rsp_async_update_model_builder(*(fbb.get()));
  rsp_async_update_model_builder.add_retcode(retcode);
  rsp_async_update_model_builder.add_reason(fbs_reason);
  rsp_async_update_model_builder.add_iteration(iteration);
  auto rsp_async_update_model = rsp_async_update_model_builder.Finish();
  fbb->Finish(rsp_async_update_model);
}

REG_ROUND_KERNEL(asyncUpdateModel, AsyncUpdateModelKernel)
}  // namespace ps
}  // namespace mindspore
