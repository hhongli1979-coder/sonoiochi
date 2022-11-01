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
#include "src/litert/pack_weight_manager.h"
#include <vector>
#include "src/common/graph_util.h"
namespace mindspore::lite {
namespace {
#ifndef __ANDROID__
constexpr size_t kMemAlignSize = 64;
#endif
}  // namespace
PackWeightManager *PackWeightManager::GetInstance() {
  static PackWeightManager instance;
  return &instance;
}

size_t PackWeightManager::GetRunnerID() {
  auto id = runner_id_;
  runner_ids_.push_back(id);
  runner_id_++;
  MS_LOG(INFO) << "generate runner id: " << id;
  return id;
}

void PackWeightManager::ReleaseRunnerBuf(size_t runner_id) {
  if (shared_runner_buf_.find(std::to_string(runner_id)) == shared_runner_buf_.end()) {
    MS_LOG(ERROR) << "can not find runner id: " << runner_id << " release runner buf failed, runner id: ";
    return;
  }
  MS_LOG(INFO) << "release model buf of runner id: " << runner_id;
  auto fb_model_buf = shared_runner_buf_[std::to_string(runner_id)].fb_model_buf;
  if (fb_model_buf != nullptr) {
    free(fb_model_buf);
    fb_model_buf = nullptr;
  }
  shared_runner_buf_.erase(std::to_string(runner_id));
}

void *PackWeightManager::GetFbModelBuf(size_t *data_size, bool *is_shared_fb_buf,
                                       std::map<std::string, std::map<std::string, std::string>> config_info) {
  auto id = config_info.find(lite::kIDs);
  if (id != config_info.end()) {
    auto item_runner_id = id->second.find(lite::kRunnerID);
    if (item_runner_id != id->second.end()) {
      // get runner id
      auto runner_id = id->second[kRunnerID];
      *is_shared_fb_buf = true;
      if (shared_runner_buf_.find(runner_id) != shared_runner_buf_.end()) {
        *data_size = shared_runner_buf_[runner_id].buf_size;
        return shared_runner_buf_[runner_id].fb_model_buf;
      }
    } else {
      MS_LOG(ERROR) << "config info not find runner id, numa id or worker id.";
      return nullptr;
    }
  }
  MS_LOG(INFO) << "can not find model buf in all store Pb model buf";
  return nullptr;
}

STATUS PackWeightManager::StoreFbModelBuf(void *model_buf, size_t *data_size,
                                          std::map<std::string, std::map<std::string, std::string>> config_info) {
  // todo: this model buf need free by user
  auto id = config_info.find(kIDs);
  if (id != config_info.end()) {
    auto item_runner_id = id->second.find(lite::kRunnerID);
    auto item_numa_id = id->second.find(lite::kNumaID);
    auto item_worker_id = id->second.find(lite::kWorkerID);
    if (item_runner_id != id->second.end() && item_numa_id != id->second.end() && item_worker_id != id->second.end()) {
      auto runner_id = id->second[lite::kRunnerID];
      auto numa_id = std::atoi(id->second[lite::kNumaID].c_str());
      NumaFbModelBuf buf = {model_buf, *data_size, numa_id};
      shared_runner_buf_[runner_id] = buf;
      return RET_OK;
    }
  }
  return RET_ERROR;
}

bool PackWeightManager::IsCopyTensor(int op_type) {
#ifdef SHARING_MODEL_WEIGHT
  return true;
#endif
  if (IsPackedOp(op_type)) {
    return true;
  }
  return false;
}

STATUS PackWeightManager::InitPackWeightManagerByBuf(const char *model_buf, size_t model_size, int numa_id) {
#ifdef SHARING_MODEL_WEIGHT
  if (pack_weight_ == nullptr) {
    pack_weight_ = std::make_shared<PackWeight>();
    if (pack_weight_ == nullptr) {
      MS_LOG(ERROR) << "pack_weight_ is nullptr.";
      return RET_ERROR;
    }
  }
  //  bool copy_buf = numa_id != -1 ? true : false;
  bool copy_buf = true;
  return pack_weight_->InitPackWeightByBuf(model_buf, model_size, numa_id, copy_buf);
#endif
  return RET_OK;
}

char *PackWeightManager::GetSharedModelBuf(const char *model_buf, int numa_id) {
#ifdef SHARING_MODEL_WEIGHT
  return pack_weight_->GetSharedModelBuf(model_buf, numa_id);
#endif
  MS_LOG(INFO) << "model buf not shared.";
  return const_cast<char *>(model_buf);
}

STATUS PackWeightManager::StoreOriginTensorData(Model *model, std::vector<Tensor *> *all_tensors) {
#ifdef SHARING_MODEL_WEIGHT
  MS_CHECK_TRUE_MSG(model != nullptr, RET_ERROR, "model is nullptr in pack weight manager.");
  if (pack_weight_ == nullptr) {
    MS_LOG(DEBUG) << "define SHARING_MODEL_WEIGHT but not use parallel predict.";
    return RET_OK;
  }
  auto lite_model = reinterpret_cast<LiteModel *>(model);
  auto kernel_num = model->graph_.all_nodes_.size();
  for (size_t i = 0; i < kernel_num; i++) {
    auto node = model->graph_.all_nodes_[i];
    for (size_t j = 0; j < node->input_indices_.size(); j++) {
      auto tensor_index = node->input_indices_[j];
      auto src_tensor = lite_model->GetSchemaTensor(tensor_index);
      if (src_tensor == nullptr || src_tensor->handler() == nullptr || src_tensor->data() == nullptr ||
          src_tensor->length() == 0) {
        continue;
      }
      if (all_tensors->at(tensor_index)->own_data()) {
        auto status = pack_weight_->ReplaceOriginTensorData(lite_model->buf, all_tensors, tensor_index);
        if (status != RET_OK) {
          MS_LOG(DEBUG) << "ReplaceOriginTensorData failed.";
          return RET_ERROR;
        }
      }
      auto status = pack_weight_->StoreOriginTensorData(lite_model->buf, all_tensors->at(tensor_index)->data());
      if (status != RET_OK) {
        MS_LOG(DEBUG) << "data not packed.";
        return RET_ERROR;
      }
    }
  }
#endif
  return RET_OK;
}

void *PackWeightManager::ReplaceFp16Data(void *origin_fp16_data, size_t size, bool *replace) {
#ifdef SHARING_MODEL_WEIGHT
  *replace = true;
  return pack_weight_->ReplaceFp16Data(origin_fp16_data, size);
#endif
  *replace = false;
  return nullptr;
}

void *PackWeightManager::MallocData(size_t size) {
  if (size > MAX_MALLOC_SIZE || size == 0) {
    MS_LOG(ERROR) << "malloc size is wrong.";
    return nullptr;
  }
  void *data = nullptr;
#ifdef _WIN32
  size_t round_size = (size + kMemAlignSize - 1) & (~(kMemAlignSize - 1));
  data = _aligned_malloc(round_size, kMemAlignSize);
  if (data == nullptr) {
    MS_LOG(ERROR) << "malloc failed.";
    return nullptr;
  }
#elif defined(__ANDROID__)
  data = malloc(size);
  if (data == nullptr) {
    MS_LOG(ERROR) << "malloc failed.";
    return nullptr;
  }
#else
  size_t round_size = (size + kMemAlignSize - 1) & (~(kMemAlignSize - 1));
  auto ret = posix_memalign(&data, kMemAlignSize, round_size);
  if (ret != 0) {
    MS_LOG(ERROR) << "posix_memalign failed.";
    return nullptr;
  }
#endif
  return data;
}

void *PackWeightManager::GetPackData(const void *tensor_data, const size_t size, bool *is_packed) {
#ifdef SHARING_MODEL_WEIGHT
  if (pack_weight_ == nullptr) {
    void *data = MallocData(size);
    *is_packed = false;
    return data;
  }
  return pack_weight_->GetPackData(tensor_data, size, is_packed);
#endif
  void *data = MallocData(size);
  *is_packed = false;
  return data;
}

void PackWeightManager::FreeData(void *tensor_data) {
  if (tensor_data != nullptr) {
#ifdef _WIN32
    _aligned_free(tensor_data);
#else
    free(tensor_data);
#endif
    tensor_data = nullptr;
  }
}

void PackWeightManager::Free(void *tensor_data) {
#ifdef SHARING_MODEL_WEIGHT
  if (pack_weight_ == nullptr) {
    FreeData(tensor_data);
  }
  return;
#endif
  FreeData(tensor_data);
}

void PackWeightManager::FreePackWeight(std::vector<char *> model_bufs) {
#ifdef SHARING_MODEL_WEIGHT
  if (pack_weight_ != nullptr) {
    pack_weight_->FreePackWeight(model_bufs, false);
  }
#endif
  return;
}
void PackWeightManager::DeleteOriginModelBufInfo(const char *model_buf) {
#ifdef SHARING_MODEL_WEIGHT
  if (pack_weight_ != nullptr) {
    pack_weight_->DeleteOriginModelBufInfo(model_buf);
  }
#endif
  return;
}
}  // namespace mindspore::lite
