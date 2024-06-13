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

#ifndef MINDSPORE_CORE_UTILS_ENV_MANAGER_H_
#define MINDSPORE_CORE_UTILS_ENV_MANAGER_H_

#include <string>

#include "utils/hash_map.h"
#include "include/common/visible.h"

namespace mindspore {
class COMMON_EXPORT EnvManager {
 public:
  ~EnvManager() = default;

  static EnvManager &GetInstance();

  const std::string GetEnv(const std::string &key, const std::string &default_value = "");

 private:
  EnvManager() = default;

 private:
  HashMap<std::string, std::string> env_value_map_;
};
}  // namespace mindspore

#endif  // MINDSPORE_CORE_UTILS_ENV_MANAGER_H_
