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
#include "src/cxx_api/model/model_pool.h"
#include "src/common/log.h"
#include "src/common/utils.h"
namespace mindspore {
Status ModelPool::Init(const std::string &model_path, ModelType model_type, const ModelPoolContex &model_context,
                       const Key &dec_key, const std::string &dec_mode) {
  for (int i = 0; i < num_models_; i++) {
    if (model_context.empty()) {
      MS_LOG(ERROR) << "create context failed.";
      return kLiteError;
    }
    auto model = std::make_shared<Model>();
    auto status = model->Build(model_path, model_type, model_context[i], dec_key, dec_mode);
    if (status != kSuccess) {
      MS_LOG(ERROR) << "model build failed in ModelPool Init";
      return status;
    }
    model_queue_.push(model);
  }
  return kSuccess;
}

Status ModelPool::Init(const void *model_data, size_t data_size, ModelType model_type,
                       const ModelPoolContex &model_context, const Key &dec_key, const std::string &dec_mode) {
  for (int i = 0; i < num_models_; i++) {
    if (model_context.empty()) {
      MS_LOG(ERROR) << "create context failed.";
      return kLiteError;
    }
    auto model = std::make_shared<Model>();
    auto status = model->Build(model_data, data_size, model_type, model_context[i], dec_key, dec_mode);
    if (status != kSuccess) {
      MS_LOG(ERROR) << "model build failed in ModelPool Init";
      return status;
    }
    model_queue_.push(model);
  }
  return kSuccess;
}

Status ModelPool::Init(GraphCell graph, const ModelPoolContex &model_context,
                       const std::shared_ptr<TrainCfg> &train_cfg) {
  for (int i = 0; i < num_models_; i++) {
    if (model_context.empty()) {
      MS_LOG(ERROR) << "create context failed.";
      return kLiteError;
    }
    auto model = std::make_shared<Model>();
    auto status = model->Build(graph, model_context[i], train_cfg);
    if (status != kSuccess) {
      MS_LOG(ERROR) << "model build failed in ModelPool Init";
      return status;
    }
    model_queue_.push(model);
  }
  return kSuccess;
}

Status ModelPool::ModelRun(std::shared_ptr<mindspore::Model> model, const std::vector<MSTensor> &inputs,
                           std::vector<MSTensor> *outputs, const MSKernelCallBack &before,
                           const MSKernelCallBack &after) {
  auto status = model->Predict(inputs, outputs, before, after);
  if (status != kSuccess) {
    MS_LOG(ERROR) << "model predict failed.";
    return status;
  }
  return kSuccess;
}

std::pair<std::vector<std::vector<int64_t>>, bool> ModelPool::GetModelResize(const std::vector<MSTensor> &model_inputs,
                                                                             const std::vector<MSTensor> &inputs) {
  std::unique_lock<std::mutex> model_lock(mtx_model_);
  std::vector<std::vector<int64_t>> dims;
  bool need_resize = false;
  for (size_t i = 0; i < model_inputs.size(); i++) {
    for (size_t j = 0; j < model_inputs[i].Shape().size(); j++) {
      if (model_inputs[i].Shape()[j] != inputs[i].Shape()[j]) {
        need_resize = true;
      }
    }
    dims.push_back(inputs[i].Shape());
  }
  return std::make_pair(dims, need_resize);
}

Status ModelPool::Predict(const std::vector<MSTensor> &inputs, std::vector<MSTensor> *outputs,
                          const MSKernelCallBack &before, const MSKernelCallBack &after) {
  std::shared_ptr<mindspore::Model> model = nullptr;
  {
    std::unique_lock<std::mutex> model_lock(mtx_model_);
    while (model_queue_.empty()) {
      model_cond_.wait(model_lock);
    }
    model = model_queue_.front();
    if (model == nullptr) {
      MS_LOG(ERROR) << "model is nullptr";
      return kLiteNullptr;
    }
    model_queue_.pop();
  }  // scope of model_lock

  // model
  auto model_input = model->GetInputs();
  if (model_input.size() != inputs.size()) {
    MS_LOG(ERROR) << "model input size is: " << model_input.size() << ", but get input size is: " << inputs.size();
    return kLiteError;
  }
  auto resize_pair = GetModelResize(model_input, inputs);
  if (resize_pair.second) {
    auto dims = resize_pair.first;
    auto status = model->Resize(model->GetInputs(), dims);
    if (status != kSuccess) {
      MS_LOG(ERROR) << "model pool resize failed.";
      return kLiteError;
    }
  }
  auto future_status =
    std::async(std::launch::async, &ModelPool::ModelRun, this, model, inputs, outputs, before, after);
  auto status = future_status.get();
  if (status != kSuccess) {
    MS_LOG(ERROR) << "model predict failed in ModelPool.";
    return status;
  }
  mtx_model_.lock();
  model_queue_.push(model);
  model_cond_.notify_one();
  mtx_model_.unlock();
  return kSuccess;
}
}  // namespace mindspore
#endif
