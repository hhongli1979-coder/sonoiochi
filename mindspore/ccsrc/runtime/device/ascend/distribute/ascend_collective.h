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

#ifndef MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_DISTRIBUTE_ASCEND_COLLECTIVE_H
#define MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_DISTRIBUTE_ASCEND_COLLECTIVE_H

#include <dlfcn.h>
#include <vector>
#include <string>
#include <map>
#include "hccl/hccl_types.h"
namespace mindspore {
namespace device {
namespace ascend {
namespace collective {
class HcclCollectiveGroup {
 public:
  HcclCollectiveGroup(HcclCollectiveGroup const &) = delete;
  HcclCollectiveGroup &operator=(const HcclCollectiveGroup &) = delete;
  static HcclCollectiveGroup &instance();
  bool InitCollective();
  void FinalizeCollective();
  HcclComm GetGroupComm(const std::string &name);
  int GetDeviceId();
  int GetRankId(const std::string &name = "hccl_world_group");
  int GetRankSize(const std::string &name = "hccl_world_group");
  void CreateCommGroup(const std::string &name, const std::vector<unsigned int> &ranks);
  void DestroyCommGroup();
  const void *collective_handle() const { return collective_handle_; }

 private:
  HcclCollectiveGroup() : inited_(false) {}
  ~HcclCollectiveGroup() = default;
  bool inited_;
  void *collective_handle_{nullptr};
};
}  // namespace collective
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_DISTRIBUTE_ASCEND_COLLECTIVE_H
