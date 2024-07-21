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

#ifndef MINDSPORE_CORE_UTILS_HETEROGENEOUS_INFO_MANAGER_H_
#define MINDSPORE_CORE_UTILS_HETEROGENEOUS_INFO_MANAGER_H_

#include <shared_mutex>

#include "ir/anf.h"
#include "utils/hash_map.h"

namespace mindspore {
struct HeterogeneousInfo {
  HeterogeneousInfo() = default;

  HeterogeneousInfo(const HeterogeneousInfo &other);

  // Host address ptr where data is stored.
  void *host_ptr_{nullptr};

  // Whether the data is stored on host temporarily.
  bool temporarily_on_cpu_{true};

  // File name of the file where data is stored.
  std::string file_name_{""};

  // Whether the data is stored in host temporarily.
  bool temporarily_on_disk_{true};
};
using HeterogeneousInfoPtr = std::shared_ptr<HeterogeneousInfo>;

// HeterogeneousInfoManager store and manage a map of HeterogeneousInfo which are used by SwapIn and SwapOut rtKernel:
// SwapOut kernel move data to cpu or disk, and record the info in HeterogeneousInfoManager.
// SwapIn kernel that have the same key get the info from HeterogeneousInfoManager and move it back.
class MS_CORE_API HeterogeneousInfoManager {
public:
  HeterogeneousInfoManager(const HeterogeneousInfoManager &) = delete;
  HeterogeneousInfoManager &operator=(const HeterogeneousInfoManager &) = delete;

  static HeterogeneousInfoManager &GetInstance();

  void Update(size_t key, HeterogeneousInfoPtr info);
  HeterogeneousInfoPtr Get(size_t key) const;
  int64_t GetOffloadParameterSwapKey(const ParameterPtr &parameter);

private:
  HeterogeneousInfoManager() = default;
  virtual ~HeterogeneousInfoManager() = default;

  HashMap<ParameterPtr, size_t> offload_parameters_;
  HashMap<size_t, HeterogeneousInfoPtr> info_map_;
  mutable std::shared_mutex info_map_mutex_;
};
}
#endif // MINDSPORE_CORE_UTILS_HETEROGENEOUS_INFO_MANAGER_H_
