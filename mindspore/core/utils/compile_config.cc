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

#include "utils/compile_config.h"
#include <string>
#include <utility>
#include "utils/log_adapter.h"
#include "include/utils/ms_utils.h"

namespace mindspore {
MsJitConfManager &MsJitConfManager::GetInstance() noexcept {
  static MsJitConfManager instance;
  return instance;
}

void MsJitConfManager::CollectCompileConfig() {
  if (collect_finished_) {
    return;
  }

  MS_LOG(DEBUG) << "To collect MS_JIT configs.";
  ms_jit_cfg_ = common::GetEnv("MS_JIT");
  std::istringstream iss(ms_jit_cfg_);
  std::string item;

  while (std::getline(iss, item, ',')) {
    size_t pos = item.find(':');
    if (pos != std::string::npos) {
      std::string key = item.substr(0, pos);
      std::string value = item.substr(pos + 1);
      compile_config_[key] = value;
      MS_LOG(DEBUG) << "Key: " << key << ", Value: " << value;
    }
  }

  collect_finished_ = true;
}

void MsJitConfManager::SetConfig(const std::string &config_name, const std::string &value, bool overwrite) {
  if (!overwrite && compile_config_.find(config_name) != compile_config_.end()) {
    return;
  }
  compile_config_.insert_or_assign(config_name, value);
}

std::string MsJitConfManager::GetConfig(const std::string &config_name) {
  auto it = compile_config_.find(config_name);
  return it != compile_config_.end() ? it->second : "";
}

namespace common {
std::string GetMsJitConf(const std::string &config_name) {
  return MsJitConfManager::GetInstance().GetConfig(config_name);
}

void SetMsJitConf(const std::string &config_name, const std::string &value, bool overwrite) {
  MsJitConfManager::GetInstance().SetConfig(config_name, value, overwrite);
}
}  // namespace common
}  // namespace mindspore
