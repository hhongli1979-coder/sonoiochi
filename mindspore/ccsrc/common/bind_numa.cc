/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "include/common/bind_numa.h"
#include "utils/ms_utils.h"
#include "include/common/utils/comm_manager.h"
#if !defined(_WIN32) && !defined(_WIN64) && !defined(__APPLE__)
#include "utils/numa_interface.h"
#endif

namespace mindspore {
namespace common {
namespace {
constexpr char kNumaEnableEnv[] = "MS_ENABLE_NUMA";
constexpr char kNumaEnableEnv2[] = "DATASET_ENABLE_NUMA";
}  // namespace
std::shared_ptr<void> BindNumaNode() {
  auto numa_enable = common::GetEnv(kNumaEnableEnv);
  auto numa_enable2 = common::GetEnv(kNumaEnableEnv2);
  if ((numa_enable.empty() || numa_enable != "1") && (numa_enable2.empty() || numa_enable2 != "1")) {
    return nullptr;
  }

#if !defined(_WIN32) && !defined(_WIN64) && !defined(__APPLE__) && !defined(ENABLE_ANDROID)
  uint32_t rank_id = CommManager::GetInstance().GetRank();
  MS_LOG(INFO) << "Bind numa node for rank " << rank_id;
  auto numa_handle = GetNumaAdapterHandle();
  if (numa_handle == nullptr) {
    MS_LOG(EXCEPTION) << "Load numa library failed.";
  }

  auto ret = NumaBind(numa_handle.get(), rank_id);
  if (ret != StatusCode::kSuccess) {
    MS_LOG(EXCEPTION) << "Bind numa node failed, ret = " << ret.GetErrDescription();
  }
  MS_LOG(INFO) << "Numa bind memory and cpu successful.";
  return numa_handle;
#else
  return nullptr;
#endif
}
}  // namespace common
}  // namespace mindspore
