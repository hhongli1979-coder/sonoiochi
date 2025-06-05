/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "debug/checksum/checksum_mgr.h"
#include "utils/log_adapter.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace checksum {
constexpr auto kNpuAsdEnable = "NPU_ASD_ENABLE";

int GetNpuAsdLevel() {
  std::string var = common::GetEnv(kNpuAsdEnable);
  if (var.empty()) {
    MS_VLOG(VL_ASCEND_SILENT_CHECK) << "Environment variable " << kNpuAsdEnable << " is not set, using default value 0.";
    return 0;
  }
  if (var.size() != 1  || var[0] < '0' || var[0] > '3') {
    MS_LOG(WARNING) << "Environment variable " << kNpuAsdEnable << " shoule be 0, 1, 2 or 3, but got '" << var
                    << "', using default value 0.";
    return 0;
  }
  MS_VLOG(VL_ASCEND_SILENT_CHECK) << "Environment variable " << kNpuAsdEnable << " is " << var;
  int npu_asd_level = var[0] - '0';
  return npu_asd_level;
}

bool CheckSumMgr::NeedEnableCheckSum() const {
  static int npu_asd_level = GetNpuAsdLevel();
  static int ms_mode = MsContext::GetInstance()->get_param<int>(MS_CTX_EXECUTION_MODE);
  return npu_asd_level == 2 && ms_mode == kGraphMode;
}

bool CheckSumMgr::IsCheckSumEnable() const {
    return enable_checksum_;
}

void CheckSumMgr::CheckSumStart() {
  if (!NeedEnableCheckSum()) {
    MS_LOG(WARNING) << "CheckSum is disable. Set environment variable "
                    << kNpuAsdEnable << "=2 in Graph mode to enable it.";
    return;
  }
  MS_VLOG(VL_ASCEND_SILENT_CHECK) << "CheckSum start";
  enable_checksum_ = true;
}

void CheckSumMgr::CheckSumStop() {
  MS_VLOG(VL_ASCEND_SILENT_CHECK) << "CheckSum stop";
  enable_checksum_ = false;
}
}  // namespace checksum
}  // namespace mindspore
