/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_PYNATIVE_PROFILING_H_
#define MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_PYNATIVE_PROFILING_H_

#include <map>
#include <vector>
#include <string>
#include <utility>
#include "utils/ms_utils.h"

namespace mindspore {
namespace device {
class PynativeProfiling {
 public:
  static PynativeProfiling &GetInstance() {
    static PynativeProfiling instance;
    return instance;
  }

  void SaveOpCostTime(const std::string &op_name, float cost);

  void DumpOpCostTime();

 private:
  PynativeProfiling() = default;
  ~PynativeProfiling() = default;
  DISABLE_COPY_AND_ASSIGN(PynativeProfiling);
  inline static size_t kMaxProfilingRecordNum = 10000000;
  std::vector<std::pair<std::string, float>> op_cost_time_;
};
}  // namespace device
}  // namespace mindspore

#endif  // MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_PYNATIVE_PROFILING_H_
