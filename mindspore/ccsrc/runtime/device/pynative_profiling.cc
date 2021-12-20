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

#include "runtime/device/pynative_profiling.h"
#include <iostream>
#include <fstream>
#include <utility>
#include "utils/ms_context.h"

namespace mindspore {
namespace device {
void PynativeProfiling::DumpOpCostTime() {
  auto context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context);
  uint32_t device_id = context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  std::ofstream dump_file("profiling_dump_file_device_" + std::to_string(device_id) + ".csv");
  dump_file.setf(std::ios::fixed, std::ios::floatfield);
  dump_file << "OpName"
            << ","
            << "CostTime" << std::endl;

  for (auto &item : op_cost_time_) {
    dump_file << item.first << "," << item.second << std::endl;
  }
}

void PynativeProfiling::SaveOpCostTime(const std::string &op_name, float cost) {
  if (op_cost_time_.size() < kMaxProfilingRecordNum) {
    op_cost_time_.emplace_back(op_name, cost);
  }
}
}  // namespace device
}  // namespace mindspore
