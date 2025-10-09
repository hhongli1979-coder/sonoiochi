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

#include "mindspore/ccsrc/pynative/utils/pyboost/functions/auto_grad_guard.h"
#include "utils/ms_context.h"
#include "include/runtime/pipeline/pipeline.h"
#include "utils/device_manager_conf.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
OpStatus::OpStatus() { device_target = DeviceManagerConf::GetInstance()->device_type(); }

OpRunStatus &OpRunStatus::Get() {
  static OpRunStatus instance;
  return instance;
}

OpRunStatus::OpRunStatus() { cur_device_ = DeviceManagerConf::GetInstance()->device_type(); }

void OpRunStatus::HeterBarrier(device::DeviceType device) {
  if (cur_device_ != device) {
    MS_LOG(DEBUG) << "Current device " << device::GetDeviceNameByType(cur_device_) << " incoming device "
                  << device::GetDeviceNameByType(device);
    cur_device_ = device;
    runtime::Pipeline::Get().WaitAll();
  }
}

std::set<std::string> SplitToSet(const std::string& str, char delimiter = '|') {
  std::set<std::string> result;
  std::stringstream ss(str);
  std::string item;

  while (std::getline(ss, item, delimiter)) {
    if (!item.empty()) {
      result.insert(item);
    }
  }

  return result;
}

bool DisableAutoH2D(const std::string &op_name) {
  static bool disable = common::GetEnv("MS_DEV_DISABLE_AUTO_H2D") == "1";
  static std::string white_list = common::GetEnv("MS_DEV_H2D_WHITE_LIST");
  static std::set<std::string> white_list_set = SplitToSet(white_list);

  if (white_list_set.find(op_name) != white_list_set.end()) {
    MS_LOG(DEBUG) << op_name << " in while list";
    // not disable h2d.
    return false;
  }
  MS_LOG(DEBUG) << op_name << " Not in while list";
  return disable;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
