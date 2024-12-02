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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_HAL_PROFILER_MSTX_MGR_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_HAL_PROFILER_MSTX_MGR_H_

#include <atomic>
#include <mutex>
#include <unordered_set>
#include <unordered_map>
#include "acl/acl_prof.h"
#include "pybind_api/hal/stream_py.h"

namespace mindspore {
namespace profiler {
namespace ascend {
typedef uint64_t mstxRangeId;
class MstxMgr {
 public:
  MstxMgr() = default;
  ~MstxMgr() = default;

  static MstxMgr &GetInstance() {
    static MstxMgr instance;
    return instance;
  }

  void Mark(const char *message, const aclrtStream stream);
  int RangeStart(const char *message, const aclrtStream stream);
  void RangeEnd(int id);

  void Enable();
  void Disable();
  bool IsEnable();

 private:
  bool IsProfEnable();
  bool IsMsptiEnable();
  bool IsMsptiEnableImpl();

 private:
  std::atomic<bool> isEnable_{false};
  std::atomic<int> msRangeId_{1};
  std::unordered_set<int> ptRangeIdsWithStream_;
  std::mutex mtx_;
};

struct MstxRange {
  int rangeId{0};
  MstxRange(const std::string &message, aclrtStream stream)
  {
    if (MstxMgr::GetInstance().IsEnable()) {
      rangeId = MstxMgr::GetInstance().RangeStart(message.c_str(), stream);
    }
  }

  ~MstxRange()
  {
    if (MstxMgr::GetInstance().IsEnable()) {
      MstxMgr::GetInstance().RangeEnd(rangeId);
    }
  }
};

void MstxMarkWrapper(const std::string &message, 
                    const std::shared_ptr<mindspore::hal::StreamPy> &stream = nullptr);

int MstxRangeStartWrapper(const std::string &message,
                         const std::shared_ptr<mindspore::hal::StreamPy> &stream = nullptr);

void MstxRangeEndWrapper(int range_id);

}  // namespace ascend
}  // namespace profiler
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_HAL_PROFILER_MSTX_MGR_H_
