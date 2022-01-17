/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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
#ifdef USING_SERVING
#include "src/cxx_api/model/model_pool_manager.h"
#include <unistd.h>
#include "src/common/log.h"
namespace mindspore {
namespace {
std::vector<std::vector<int>> GetBindStrategy(int model_num, int thread_num) {
  std::vector<std::vector<int>> all_model_bind_list;
  int core_num = sysconf(_SC_NPROCESSORS_CONF);
  // not enough to bind for model
  std::vector<int> bind_id;
  int core_id = 0;
  for (int i = 0; i < model_num; i++) {
    for (int j = 0; j < thread_num; j++) {
      if (core_id >= core_num) {
        core_id = 0;
      }
      bind_id.push_back(core_id);
      core_id++;
    }
    all_model_bind_list.push_back(bind_id);
  }
  return all_model_bind_list;
}
}  // namespace
ModelPoolManager *ModelPoolManager::GetInstance() {
  static ModelPoolManager instance;
  return &instance;
}

ModelPoolContex ModelPoolManager::CreateModelPoolContext(const std::shared_ptr<Context> &model_context) {
  ModelPoolContex model_pool_context;
  auto all_model_bind_list = GetBindStrategy(mum_models_, static_cast<int>(model_context->GetThreadNum()));
  for (size_t i = 0; i < mum_models_; i++) {
    auto context = std::make_shared<Context>();
    if (context == nullptr) {
      MS_LOG(ERROR) << "New Context failed.";
      return {};
    }
    context->SetThreadNum(model_context->GetThreadNum());
    context->SetEnableParallel(model_context->GetEnableParallel());
    if (model_context->GetThreadAffinityMode() != 0) {
      // bind by core id
      context->SetThreadAffinity(all_model_bind_list[i]);
    } else {
      // not bind core
      context->SetThreadAffinity(model_context->GetThreadAffinityMode());
    }
    auto &device_list = context->MutableDeviceInfo();
    std::shared_ptr<CPUDeviceInfo> device_info = std::make_shared<CPUDeviceInfo>();
    device_info->SetEnableFP16(false);
    device_list.push_back(device_info);
    model_pool_context.push_back(context);
  }
  return model_pool_context;
}

Status ModelPoolManager::Init(const std::string &model_path, ModelType model_type,
                              const std::shared_ptr<Context> &model_context, const Key &dec_key,
                              const std::string &dec_mode) {
  if (model_pool_ == nullptr) {
    model_pool_ = std::make_shared<ModelPool>(mum_models_);
  }
  auto model_pool_context = CreateModelPoolContext(model_context);
  if (model_pool_context.empty()) {
    MS_LOG(ERROR) << "model pool manager create model context failed.";
    return kLiteError;
  }
  auto status = model_pool_->Init(model_path, model_type, model_pool_context, dec_key, dec_mode);
  if (status != kSuccess) {
    MS_LOG(ERROR) << "model pool init failed.";
    return kLiteError;
  }
  return status;
}

Status ModelPoolManager::Predict(const std::vector<MSTensor> &inputs, std::vector<MSTensor> *outputs,
                                 const MSKernelCallBack &before, const MSKernelCallBack &after) {
  if (model_pool_ == nullptr) {
    MS_LOG(ERROR) << "model pool manager is nullptr, you should Init().";
    return kLiteNullptr;
  }
  auto status = model_pool_->Predict(inputs, outputs, before, after);
  if (status != kSuccess) {
    MS_LOG(ERROR) << "model pool predict failed.";
    return kLiteError;
  }
  return status;
}
}  // namespace mindspore
#endif
