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

#include "ps/server/kernel/round/async_get_model_kernel.h"
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "ps/server/model_storage.h"

namespace mindspore {
namespace ps {
void AsyncGetModelKernel::Init(size_t) {
  train_engine_ = &TrainEngine::GetInstance();
  MS_EXCEPTION_IF_NULL(train_engine_);
  if (!train_engine_->IsInited()) {
    MS_LOG(EXCEPTION) << "Train engine must be initialized in server pipeline.";
    return;
  }
}

bool AsyncGetModelKernel::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                 const std::vector<AddressPtr> &outputs) {
  MS_LOG(INFO) << "Launching AsyncGetModelKernel kernel.";
  void *req_data = inputs[0]->addr;
  std::shared_ptr<FBBuilder> fbb = std::make_shared<FBBuilder>();
  if (fbb == nullptr || req_data == nullptr) {
    MS_LOG(ERROR) << "FBBuilder builder or req_data is nullptr.";
    return false;
  }
  // const RequestAsyncGetModel *async_get_model_req = flatbuffers::GetRoot<RequestAsyncGetModel>(req_data);
  auto feature_map = train_engine_->HandleAsyncGetModelMsg();
  BuildAsyncGetModelRsp(fbb, schema::ResponseCode_SUCCEED, "AsyncGetModel success.", kernel_context().curr_iter_num(),
                        feature_map);
  GenOutput(outputs, fbb->GetBufferPointer(), fbb->GetSize());
  return true;
}

void AsyncGetModelKernel::BuildAsyncGetModelRsp(std::shared_ptr<FBBuilder> fbb, const schema::ResponseCode retcode,
                                                const std::string &reason, const size_t iter,
                                                const std::map<std::string, AddressPtr> &feature_maps) {
  auto fbs_reason = fbb->CreateString(reason);
  std::vector<flatbuffers::Offset<schema::FeatureMap>> fbs_feature_maps;
  for (auto feature_map : feature_maps) {
    auto fbs_weight_fullname = fbb->CreateString(feature_map.first);
    auto fbs_weight_data =
      fbb->CreateVector(reinterpret_cast<float *>(feature_map.second->addr), feature_map.second->size / sizeof(float));
    auto fbs_feature_map = schema::CreateFeatureMap(*(fbb.get()), fbs_weight_fullname, fbs_weight_data);
    fbs_feature_maps.push_back(fbs_feature_map);
  }
  auto fbs_feature_maps_vector = fbb->CreateVector(fbs_feature_maps);

  schema::ResponseGetModelBuilder rsp_async_get_model_builder(*(fbb.get()));
  rsp_async_get_model_builder.add_retcode(retcode);
  rsp_async_get_model_builder.add_reason(fbs_reason);
  rsp_async_get_model_builder.add_iteration(static_cast<int>(iter));
  rsp_async_get_model_builder.add_feature_map(fbs_feature_maps_vector);
  auto rsp_async_get_model = rsp_async_get_model_builder.Finish();
  fbb->Finish(rsp_async_get_model);
  return;
}

REG_ROUND_KERNEL(asyncGetModel, AsyncGetModelKernel)
}  // namespace ps
}  // namespace mindspore
