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

#include <sstream>
#include <utility>
#include "plugin/device/ascend/hal/profiler/mstx_mgr.h"
#include "transform/symbol/mstx_symbol.h"
#include "transform/symbol/symbol_utils.h"

namespace mindspore {
namespace profiler {
namespace ascend {

static std::unordered_map<int, mstxRangeId> g_rangeIdMap;
static std::mutex g_rangeIdMapMtx;

static std::string RealPath(const std::string &path) {
  if (path.empty() || path.size() > PATH_MAX) {
    return "";
  }
  char realPath[PATH_MAX] = {0};
  if (realpath(path.c_str(), realPath) == nullptr) {
    return "";
  }
  return std::string(realPath);
}

void MstxMgr::Mark(const char *message, const aclrtStream stream) {
  MS_LOG(INFO) << "Start to mstx mark";
  if (!IsEnable()) {
    return;
  }
  CALL_MSTX_API(mstxMarkA, message, stream);
}

int MstxMgr::RangeStart(const char *message, const aclrtStream stream) {
  MS_LOG(INFO) << "Start to mstx range start";
  if (!IsEnable()) {
    return 0;
  }
  int msRangeId = msRangeId_++;
  auto id = CALL_MSTX_API(mstxRangeStartA, message, stream);
  if (id == 0) {
    return 0;
  } else {
    {
      std::lock_guard<std::mutex> lock(g_rangeIdMapMtx);
      g_rangeIdMap.insert(std::make_pair(msRangeId, id));
    }
    if (stream != nullptr) {
      std::lock_guard<std::mutex> lock(mtx_);
      ptRangeIdsWithStream_.insert(msRangeId);
    }
    return msRangeId;
  }
}

void MstxMgr::RangeEnd(int msRangeId) {
  MS_LOG(INFO) << "Start to mstx range end, id: " << msRangeId;
  if (msRangeId == 0 || !IsEnable()) {
    return;
  }
  mstxRangeId id = 0;
  {
    std::lock_guard<std::mutex> lock(g_rangeIdMapMtx);
    auto iter = g_rangeIdMap.find(msRangeId);
    if (iter == g_rangeIdMap.end()) {
      return;
    }
    id = iter->second;
    g_rangeIdMap.erase(iter);
  }

  CALL_MSTX_API(mstxRangeEnd, id);
}

void MstxMgr::Enable() {
  MS_LOG(INFO) << "enable mstx";
  isEnable_.store(true);
}

void MstxMgr::Disable() {
  MS_LOG(INFO) << "disable mstx";
  isEnable_.store(false);
}

bool MstxMgr::IsProfEnable() { return isEnable_.load(); }

bool MstxMgr::IsMsptiEnableImpl()
{
  bool ret = false;
  const char* envVal = std::getenv("LD_PRELOAD");
  if (envVal == nullptr) {
    return ret;
  }
  static const std::string soName = "libmspti.so";
  std::stringstream ss(envVal);
  std::string path;
  while (std::getline(ss, path, ':')) {
    path = RealPath(path);
    if ((path.size() > soName.size()) && (path.substr(path.size() - soName.size()) == soName)) {
      ret = true;
      break;
    }
  }
  return ret;
}

bool MstxMgr::IsMsptiEnable() {
  static bool isEnable = IsMsptiEnableImpl();
  return isEnable;
}

bool MstxMgr::IsEnable() { return IsProfEnable() || IsMsptiEnable(); }
}  // namespace ascend
}  // namespace profiler
}  // namespace mindspore
