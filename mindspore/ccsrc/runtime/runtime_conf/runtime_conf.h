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

#ifndef MINDSPORE_CCSRC_RUNTIME_RUNTIME_CONF_RUNTIME_CONF_H_
#define MINDSPORE_CCSRC_RUNTIME_RUNTIME_CONF_RUNTIME_CONF_H_

#include <string>
#include "utils/ms_utils.h"

namespace mindspore {
namespace runtime {
class RuntimeConf {
 public:
  static RuntimeConf &GetInstance() {
    static RuntimeConf instance;
    return instance;
  }

 private:
  RuntimeConf() = default;
  ~RuntimeConf() = default;
  DISABLE_COPY_AND_ASSIGN(RuntimeConf);

  std::string device_target_{""};
  uint32_t device_id_{0};

  bool launch_blocking_{false};
  uint32_t threads_num_{5};

  float mem_init_size_{2.0};
  float mem_block_increase_size_{1.0};
  float mem_max_size_{1024.0};
  std::string mem_optimize_level_{"O0"};
};
}  // namespace runtime
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_RUNTIME_RUNTIME_CONF_RUNTIME_CONF_H_
