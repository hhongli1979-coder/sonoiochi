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

#include "include/common/utils/env_manager.h"

namespace mindspore {
EnvManager &EnvManager::GetInstance() {
  static EnvManager instance;
  return instance;
}

const std::string EnvManager::GetEnv(const std::string &key, const std::string &default_value) {
  if (env_value_map_.find(key) != env_value_map_.end()) {
    // already in env_value_map, return directly
    return env_value_map_[key];
  }

  // not in env_value_map, read from env, and write to map
  auto *env_ptr = std::getenv(key.c_str());
  if (env_ptr == nullptr) {
    // env is not set, use default value
    env_value_map_[key] = default_value;
    return env_value_map_[key];
  }

  // env is set, use env value
  auto env_value = std::string(env_ptr);
  env_value_map_[key] = env_value;
  return env_value_map_[key];
}
}  // namespace mindspore
