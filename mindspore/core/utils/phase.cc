/**
 * Copyright 2022-2023 Huawei Technologies Co., Ltd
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

#include "utils/phase.h"
#include "utils/log_adapter.h"

namespace mindspore {
PhaseManager &PhaseManager::GetInstance() noexcept {
  static PhaseManager instance;
  return instance;
}

const std::map<std::string, std::string> &PhaseManager::jit_config() const {
  if (jit_config_.empty()) {
    MS_LOG(INTERNAL_EXCEPTION) << "The current jit config is empty.";
  }
  return jit_config_;
}
}  // namespace mindspore
