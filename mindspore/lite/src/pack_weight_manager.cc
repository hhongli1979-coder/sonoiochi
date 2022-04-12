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
#include "src/pack_weight_manager.h"
namespace mindspore::lite {
PackWeightManager *PackWeightManager::GetInstance() {
  static PackWeightManager instance;
  return &instance;
}

STATUS PackWeightManager::InitWeightManagerByBuf(const char *model_buf, size_t model_size, int numa_id,
                                                 const std::shared_ptr<Allocator> &alloc) {
  MS_CHECK_TRUE_MSG(model_buf != nullptr, RET_ERROR, "model buf is nullptr in pack weight manager.");
  save_allocators_.insert(std::make_pair(alloc, numa_id));
  if (use_allocators_.find(numa_id) != use_allocators_.end()) {
    MS_LOG(DEBUG) << "same numa id, use same const weight.";
    return RET_OK;
  }
  if (numa_model_buf_.find(numa_id) != numa_model_buf_.end()) {
    MS_LOG(DEBUG) << "same numa id, use same model buf.";
    return RET_OK;
  }
  // model buf and weight use same allocator, create in weight pack manager
  auto allocator = std::make_shared<DynamicMemAllocator>(numa_id);
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "allocator is nullptr in pack weight manager.";
    return RET_ERROR;
  }
  auto new_model_buf = static_cast<char *>(allocator->Malloc(model_size));
  if (new_model_buf == nullptr) {
    MS_LOG(ERROR) << "new model buf is nullptr in pack weight manager.";
    return RET_ERROR;
  }
  memcpy(new_model_buf, model_buf, model_size);
  numa_model_buf_.insert(std::make_pair(numa_id, new_model_buf));
  use_allocators_.insert(std::make_pair(numa_id, allocator));
  auto *model_const_weight = new (std::nothrow) ModelConstWeight();
  if (model_const_weight == nullptr) {
    MS_LOG(ERROR) << "model const weight is nullptr.";
    return RET_ERROR;
  }
  model_const_weight->numa_id = numa_id;
  buf_model_weight_[new_model_buf] = model_const_weight;
  return RET_OK;
}

char *PackWeightManager::GetNumaModelBuf(int numa_id) {
  if (numa_model_buf_.find(numa_id) == numa_model_buf_.end()) {
    MS_LOG(ERROR) << "can not find numa id in saved model buf.";
    return nullptr;
  }
  return numa_model_buf_[numa_id];
}

void PackWeightManager::InitWeightManagerByPath(const std::string &model_path, const char *model_buf) {
  MS_CHECK_TRUE_RET_VOID(model_buf != nullptr);
  if (path_model_buf_.find(model_path) == path_model_buf_.end()) {
    auto *model_const_weight = new (std::nothrow) ModelConstWeight();
    if (model_const_weight == nullptr) {
      return;
    }
    path_model_weight_[model_path] = model_const_weight;
  }
  path_model_buf_[model_path].push_back(model_buf);
}

STATUS PackWeightManager::StoreLiteModel(const char *model_buf, const Model *model) {
  MS_CHECK_TRUE_MSG(model_buf != nullptr, RET_ERROR, "model buf is nullptr in packed weight");
  MS_CHECK_TRUE_MSG(model != nullptr, RET_ERROR, "model is nullptr in packed weight");
  for (auto &item : path_model_buf_) {
    auto &model_bufs = item.second;
    auto path = item.first;
    if (find(model_bufs.begin(), model_bufs.end(), model_buf) != model_bufs.end()) {
      path_model_weight_[path]->lite_models.push_back(model);
      return RET_OK;
    }
  }
  {
    if (buf_model_weight_.find(model_buf) == buf_model_weight_.end()) {
      MS_LOG(ERROR) << "store model failed.";
      return RET_ERROR;
    }
    buf_model_weight_[model_buf]->lite_models.push_back(model);
  }
  return RET_OK;
}

void *PackWeightManager::GetTensorData(const LiteModel *model, const SchemaTensorWrapper *origin_tensor,
                                       size_t tensor_index) {
  MS_CHECK_TRUE_RET(model != nullptr, nullptr);
  for (auto &item : path_model_weight_) {
    auto &path = item.first;
    auto &model_weight = item.second;
    auto &models = model_weight->lite_models;
    if (find(models.begin(), models.end(), model) != models.end()) {
      if (model_weight->packed_weight.find(tensor_index) != model_weight->packed_weight.end()) {
        return model_weight->packed_weight[tensor_index];
      }
      path_model_weight_[path]->origin_weight[tensor_index] = origin_tensor->data();
      path_model_weight_[path]->origin_data_index[origin_tensor->data()] = tensor_index;
      return nullptr;
    }
  }
  for (auto &item : buf_model_weight_) {
    auto &model_buf = item.first;
    auto &model_weight = item.second;
    auto &models = model_weight->lite_models;
    if (find(models.begin(), models.end(), model) != models.end()) {
      if (model_weight->packed_weight.find(tensor_index) != model_weight->packed_weight.end()) {
        return model_weight->packed_weight[tensor_index];
      }
      buf_model_weight_[model_buf]->origin_weight[tensor_index] = origin_tensor->data();
      buf_model_weight_[model_buf]->origin_data_index[origin_tensor->data()] = tensor_index;
      return nullptr;
    }
  }
  MS_LOG(DEBUG) << "tensor data not packed.";
  return nullptr;
}

std::pair<PackStatus, void *> PackWeightManager::FindPackedTensor(ModelConstWeight *weight, const Tensor *tensor,
                                                                  const size_t size,
                                                                  const std::shared_ptr<Allocator> &allocator) {
  std::unique_lock<std::mutex> weight_lock(mtx_weight_);
  MS_CHECK_TRUE_RET(tensor != nullptr, std::make_pair(MALLOC, nullptr));
  auto &packed_weights = weight->packed_weight;
  if (size > MAX_MALLOC_SIZE) {
    MS_LOG(ERROR) << "malloc size more than MAX_MALLOC_SIZE";
    return std::make_pair(MALLOC, nullptr);
  }
  if (weight->packed_data.find(tensor->data()) != weight->packed_data.end()) {
    return std::make_pair(PACKED, tensor->data());
  } else if (weight->origin_data_index.find(tensor->data()) != weight->origin_data_index.end()) {
    auto origin_index = weight->origin_data_index[tensor->data()];
    if (save_allocators_.find(allocator) == save_allocators_.end()) {
      MS_LOG(ERROR) << "kernel use allocator not find in origin allocator.";
      return std::make_pair(MALLOC, nullptr);
    }
    int numa_id = save_allocators_[allocator];
    void *data = use_allocators_[numa_id]->Malloc(size);
    weight->packed_data.insert(data);
    packed_weights.insert(std::make_pair(origin_index, data));
    return std::make_pair(NOTPACK, packed_weights.at(origin_index));
  }
  return std::make_pair(MALLOC, nullptr);
}

std::pair<PackStatus, void *> PackWeightManager::GetPackedTensor(const Tensor *tensor, const size_t size,
                                                                 const std::shared_ptr<Allocator> &allocator) {
  MS_CHECK_TRUE_RET(tensor != nullptr, std::make_pair(MALLOC, nullptr));
  for (auto &item : path_model_weight_) {
    auto &model_weight = item.second;
    auto packed_tensor_pair = FindPackedTensor(model_weight, tensor, size, allocator);
    if (packed_tensor_pair.second != nullptr) {
      return packed_tensor_pair;
    }
  }
  for (auto &item : buf_model_weight_) {
    auto &model_weight = item.second;
    auto packed_tensor_pair = FindPackedTensor(model_weight, tensor, size, allocator);
    if (packed_tensor_pair.second != nullptr) {
      return packed_tensor_pair;
    }
  }
  MS_LOG(DEBUG) << "not const tensor, need pack in kernel.";
  return std::make_pair(MALLOC, nullptr);
}

void PackWeightManager::DeleteSavedModelPtr(LiteModel *delete_model) {
  std::unique_lock<std::mutex> weight_lock(mtx_weight_);
  MS_CHECK_TRUE_RET_VOID(delete_model != nullptr);
  for (auto &item : path_model_weight_) {
    auto &weight = item.second;
    auto it = find(weight->lite_models.begin(), weight->lite_models.end(), delete_model);
    if (it != weight->lite_models.end()) {
      weight->lite_models.erase(it);
    }
  }
  for (auto &item : buf_model_weight_) {
    auto &weight = item.second;
    auto it = find(weight->lite_models.begin(), weight->lite_models.end(), delete_model);
    if (it != weight->lite_models.end()) {
      weight->lite_models.erase(it);
    }
  }
}

void PackWeightManager::FreePackedWeight(ModelConstWeight *weight) {
  for (auto &packed_data : weight->packed_data) {
    int numa_id = weight->numa_id;
    auto data = const_cast<void *>(packed_data);
    if (data != nullptr) {
      use_allocators_[numa_id]->Free(data);
      data = nullptr;
    }
  }
  weight->packed_weight.clear();
  weight->packed_data.clear();
  if (weight != nullptr) {
    delete weight;
    weight = nullptr;
  }
}

PackWeightManager::~PackWeightManager() {
  // free packed weight
  for (auto &item : path_model_weight_) {
    FreePackedWeight(item.second);
  }
  path_model_weight_.clear();
  for (auto &item : buf_model_weight_) {
    FreePackedWeight(item.second);
  }
  buf_model_weight_.clear();
  // free model buf
  for (auto &item : numa_model_buf_) {
    int numa_id = item.first;
    auto &model_buf = item.second;
    auto &allocator = use_allocators_[numa_id];
    allocator->Free(model_buf);
  }
  use_allocators_.clear();
}
}  // namespace mindspore::lite
