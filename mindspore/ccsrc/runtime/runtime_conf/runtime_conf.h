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

#include <memory>
#include <string>
#include "utils/ms_context.h"
#include "utils/ms_utils.h"
#include "include/backend/visible.h"

namespace mindspore {
namespace runtime {
constexpr char kLaunchBlocking[] = "launch_blocking";
class BACKEND_EXPORT RuntimeConf {
 public:
  RuntimeConf();
  ~RuntimeConf();
  RuntimeConf(const RuntimeConf &) = delete;
  RuntimeConf &operator=(const RuntimeConf &) = delete;
  static std::shared_ptr<RuntimeConf> GetInstance();

  void set_launch_blocking() {
    conf_status_[kLaunchBlocking] = true;
    launch_blocking_ = true;
  }
  bool launch_blocking() {
    auto ms_context = MsContext::GetInstance();
    MS_EXCEPTION_IF_NULL(ms_context);
    return launch_blocking_ || ms_context->get_param<bool>(MS_CTX_ENABLE_PYNATIVE_SYNCHRONIZE);
  }
  bool IsSetLaunchBlocking() { return conf_status_.count(kLaunchBlocking); }

 private:
  static std::shared_ptr<RuntimeConf> inst_context_;

  std::string device_target_;
  uint32_t device_id_;

  bool launch_blocking_;
  uint32_t threads_num_;

  float mem_init_size_;
  float mem_block_increase_size_;
  float mem_max_size_;
  std::string mem_optimize_level_;
  std::map<std::string, bool> conf_status_;
};
}  // namespace runtime
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_RUNTIME_RUNTIME_CONF_RUNTIME_CONF_H_
