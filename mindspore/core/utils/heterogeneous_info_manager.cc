/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "heterogeneous_info_manager.h"

#include <shared_mutex>

#include "utils/hash_map.h"

namespace mindspore {
HeterogeneousInfo::HeterogeneousInfo(const HeterogeneousInfo &other) {
  host_ptr_ = other.host_ptr_;
  temporarily_on_cpu_ = other.temporarily_on_cpu_;
  file_name_ = other.file_name_;
  temporarily_on_disk_ = other.temporarily_on_disk_;
}

HeterogeneousInfoManager &HeterogeneousInfoManager::GetInstance() {
  static HeterogeneousInfoManager instance;
  return instance;
}

void HeterogeneousInfoManager::Update(size_t key, HeterogeneousInfoPtr info) {
  std::unique_lock<std::shared_mutex> write_lock(info_map_mutex_);
  info_map_[key] = info;
}

HeterogeneousInfoPtr HeterogeneousInfoManager::Get(size_t key) const {
  std::shared_lock<std::shared_mutex> write_lock(info_map_mutex_);
  const auto iter = info_map_.find(key);
  if (iter == info_map_.end()) {
    return nullptr;
  }
  return iter->second;
}

int64_t HeterogeneousInfoManager::GetOffloadParameterSwapKey(const ParameterPtr &parameter) {
  const auto &iter = offload_parameters_.find(parameter);
  if (iter == offload_parameters_.end()) {
    const auto swap_key = offload_parameters_.size();
    offload_parameters_[parameter] = swap_key;
    return swap_key;
  }
  return iter->second;
}


} // namespace mindspore
