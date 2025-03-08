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
#include "debug/profiler/mstx/mstx_impl.h"
#include <sstream>
#include <string>
#include <unordered_map>
#include <mutex>
#include "debug/profiler/utils.h"

namespace mindspore {
namespace profiler {
namespace ascend {
namespace mstx {
namespace {
bool IsMsptiEnableImpl() {
  bool ret = false;
  const char *envVal = std::getenv("LD_PRELOAD");
  if (envVal == nullptr) {
    return ret;
  }
  static const std::string soName = "libmspti.so";
  std::stringstream ss(envVal);
  std::string path;
  while (std::getline(ss, path, ':')) {
    path = mindspore::profiler::Utils::RealPath(path);
    if ((path.size() > soName.size()) && (path.substr(path.size() - soName.size()) == soName)) {
      ret = true;
      break;
    }
  }
}
}  // namespace

static std::mutex g_mstxRangeIdsMtx;
static std::unordered_map<uint64_t, uint64_t> g_mstxInfoTime;

MstxEnableController::MstxEnableController() {
  auto ascendPath = mindspore::profiler::Utils::GetAscendPath();
  LoadMstxApiSymbol(ascendPath);
  isMstxSupport_ = IsSupportMstxApi();
  isMstxDomainSupport_ = IsSupportMstxDomainApi();
}

void MstxEnableController::ProfEnable() {
  MS_LOG(INFO) << "enable mstx";
  isProfEnable_.store(true);
}

void MstxEnableController::ProfDisable() {
  MS_LOG(INFO) << "disable mstx";
  isProfEnable_.store(false);
}

bool MstxEnableController::IsMsptiEnable() {
  static bool isEnable = IsMsptiEnableImpl();
  return isEnable;
}

bool MstxEnableController::IsEnable() {
  return isProfEnable_.load() || IsMsptiEnable();
}

bool MstxEnableController::IsSupportMstxApi(bool withDomain) {
  return withDomain ? isMstxDomainSupport_ : isMstxSupport_;
}

void MarkAImpl(mstxDomainHandle_t domain, const char *message, void *stream) {
  if (!MstxEnableController::GetInstance().IsEnable()) {
    return;
  }
  if (!MstxEnableController::GetInstance().IsSupportMstxApi(domain != nullptr)) {
    return;
  }
  uint64_t startTime = mindspore::profiler::Utils::getClockSyscnt();
  if (domain) {
    CALL_MSTX_API(mstxDomainMarkA, domain, message, stream);
  } else {
    CALL_MSTX_API(mstxMarkA, message, stream);
  }
  uint64_t endTime = mindspore::profiler::Utils::getClockSyscnt();
  mindspore::profiler::CollectHostInfo("Ascend", "Mstx", "Mark", startTime, endTime);
}

uint64_t RangeStartAImpl(mstxDomainHandle_t domain, const char *message, void *stream) {
  uint64_t txTaskId = 0;
  if (!MstxEnableController::GetInstance().IsEnable()) {
    return txTaskId;
  }
  if (!MstxEnableController::GetInstance().IsSupportMstxApi(domain != nullptr)) {
    return txTaskId;
  }
  uint64_t startTime = mindspore::profiler::GetClockSyscnt();
  if (domain) {
    txTaskId = CALL_MSTX_API(mstxDomainRangeStartA, domain, message, stream);
  } else {
    txTaskId = CALL_MSTX_API(mstxRangeStartA, message, stream);
  }
  if (txTaskId == 0) {
    MS_LOG(WARNING) << "Failed to call mstx range startA func for message " << message;
  }
  {
    std::lock_guard<std::mutex> lock(g_mstxRangeIdsMtx);
    g_mstxInfoTime.emplace(txTaskId, startTime);
  }
  return txTaskId;
}

void RangeEndImpl(mstxDomainHandle_t domain, uint64_t txTaskId) {
  if (!MstxEnableController::GetInstance().IsEnable()) {
    return;
  }
  if (!MstxEnableController::GetInstance().IsSupportMstxApi(domain != nullptr)) {
    return;
  }
  uint64_t startTime = 0;
  {
    std::lock_guard<std::mutex> lock(g_mstxRangeIdsMtx);
    auto iter = g_mstxInfoTime.find(txTaskId);
    if (iter == g_mstxInfoTime.end()) {
      MS_LOG(WARNING) << "Failed to find range start time for input range end id " << txTaskId;
      return;
    }
    startTime = iter->second;
    g_mstxInfoTime.erase(iter);
  }
  if (domain) {
    CALL_MSTX_API(mstxDomainRangeEnd, domain, txTaskId);
  } else {
    CALL_MSTX_API(mstxRangeEnd, txTaskId);
  }
  uint64_t endTime = mindspore::profiler::GetClockSyscnt();
  mindspore::profiler::CollectHostInfo("Ascend", "Mstx", "Range", startTime, endTime);
}

mstxDomainHandle_t CreateDomainAImpl(const char *domainName)
{
  if (!MstxEnableController::GetInstance().IsSupportMstxApi(true)) {
    return nullptr;
  }
  return CALL_MSTX_API(mstxDomainCreateA, domainName);
}

void DestroyDomainAImpl(mstxDomainHandle_t domain)
{
  if (!MstxEnableController::GetInstance().IsSupportMstxApi(true)) {
    return;
  }
  CALL_MSTX_API(mstxDomainDestroy, domain);
}

}  // namespace mstx
}  // namespace ascend
}  // namespace profiler
}  // namespace mindspore
