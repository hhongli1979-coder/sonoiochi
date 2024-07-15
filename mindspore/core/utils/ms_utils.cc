/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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
#include "utils/ms_utils.h"
#include <map>
<<<<<<< HEAD
=======
#include <set>
>>>>>>> upstream/br_base
#include <string>
#include <sstream>
#include <ostream>
#include <iostream>

namespace mindspore {
namespace common {
namespace {
const int CACHED_STR_NUM = 1 << 8;
const int CACHED_STR_MASK = CACHED_STR_NUM - 1;
std::vector<std::string> STR_HOLDER(CACHED_STR_NUM);
}  // namespace
const char *SafeCStr(const std::string &&str) {
  static std::atomic<uint32_t> index{0};
  uint32_t cur_index = index++;
  cur_index = cur_index & CACHED_STR_MASK;
  STR_HOLDER[cur_index] = str;
  return STR_HOLDER[cur_index].c_str();
}

<<<<<<< HEAD
std::string GetRuntimeConfigValue(const std::string &runtime_config) {
  static std::map<std::string, std::string> runtime_configs;
  static bool first_get_runtime_config_value = true;
  // Parse runtime config.
  if (first_get_runtime_config_value) {
    first_get_runtime_config_value = false;
    std::string env_value = GetEnv("MS_DEV_RUNTIME_CONF");
=======
namespace {
class Config {
 public:
  static std::string GetValue(const std::string &config, const std::string &config_key);
  static void Reset(const std::string &config);

 private:
  static std::map<std::string, std::map<std::string, std::string>> configs;
  static std::set<std::string> has_parsed_config;
};

std::map<std::string, std::map<std::string, std::string>> Config::configs;
std::set<std::string> Config::has_parsed_config;

std::string Config::GetValue(const std::string &config, const std::string &config_key) {
  auto ret_val = has_parsed_config.insert(config);
  if (ret_val.second) {
    // Parse config.
    std::string env_value = GetEnv(config);
>>>>>>> upstream/br_base
    if (env_value.empty()) {
      return "";
    }

    std::ostringstream oss_buf;
<<<<<<< HEAD
    oss_buf << "[MS_RUNTIME_PROF]Runtime config:";
=======
    oss_buf << "[" << config << "]Runtime config:";
>>>>>>> upstream/br_base
    std::stringstream ss(env_value);
    std::string item;
    while (std::getline(ss, item, ',')) {
      std::size_t delimiterPos = item.find(':');
      if (delimiterPos != std::string::npos) {
        std::string key = item.substr(0, delimiterPos);
        std::string value = item.substr(delimiterPos + 1);
<<<<<<< HEAD
        runtime_configs[key] = value;
        oss_buf << "  " << key << ":" << value;
=======
        oss_buf << "  " << key << ":" << value;
        configs[config][key] = value;
>>>>>>> upstream/br_base
      }
    }
    std::cout << oss_buf.str() << std::endl;
  }
<<<<<<< HEAD

  if (runtime_configs.count(runtime_config) == 0) {
    return "";
  }
  return runtime_configs.at(runtime_config);
}

bool IsEnableRuntimeConfig(const std::string &runtime_config) {
  const auto &value = GetRuntimeConfigValue(runtime_config);
=======
  auto configs_iter = configs.find(config);
  if (configs_iter == configs.end()) {
    return "";
  }
  if (configs_iter->second.count(config_key) == 0) {
    return "";
  }
  return configs_iter->second.at(config_key);
}

void Config::Reset(const std::string &config) { (void)has_parsed_config.erase(config); }
}  // namespace

MS_CORE_API void ResetConfig(const std::string &config) { Config::Reset(config); }

std::string GetConfigValue(const std::string &config, const std::string &config_key) {
  return Config::GetValue(config, config_key);
}

bool IsEnableRuntimeConfig(const std::string &runtime_config) {
  const auto &value = GetConfigValue(kRuntimeConf, runtime_config);
>>>>>>> upstream/br_base
  return ((value == "True") || (value == "true"));
}

bool IsDisableRuntimeConfig(const std::string &runtime_config) {
<<<<<<< HEAD
  const auto &value = GetRuntimeConfigValue(runtime_config);
=======
  const auto &value = GetConfigValue(kRuntimeConf, runtime_config);
  return ((value == "False") || (value == "false"));
}

std::string GetAllocConfigValue(const std::string &alloc_config) {
  const auto &value = GetConfigValue(kAllocConf, alloc_config);
  return value;
}

bool IsEnableAlllocConfig(const std::string &alloc_config) {
  const auto &value = GetAllocConfigValue(alloc_config);
  return ((value == "True") || (value == "true"));
}

bool IsDisableAlllocConfig(const std::string &alloc_config) {
  const auto &value = GetAllocConfigValue(alloc_config);
>>>>>>> upstream/br_base
  return ((value == "False") || (value == "false"));
}
}  // namespace common
}  // namespace mindspore
