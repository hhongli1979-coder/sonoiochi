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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_HAL_PROFILER_MSTX_MSTXMGR_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_HAL_PROFILER_MSTX_MSTXMGR_H_

#include <atomic>
#include <mutex>
#include <string>
#include <unordered_set>
#include <unordered_map>
#include <utility>
#include "acl/acl_prof.h"
#include "hccl/hccl_types.h"
#include "runtime/pipeline/task/task.h"
#include "plugin/device/ascend/hal/profiler/mstx/mstx_symbol.h"
#include "plugin/res_manager/ascend/stream_manager/ascend_stream_manager.h"

const char MSTX_DOMAIN_COMMUNICATION[] = "communication";
const char MSTX_DOMAIN_DEFAULT[] = "default";
const char MSTX_GETNEXT[] = "GetNext";

namespace mindspore {
namespace profiler {
namespace ascend {

enum class MstxTaskType { mark, start, end };

class MstxMgr {
 public:
  MstxMgr();
  ~MstxMgr() = default;

  static MstxMgr &GetInstance() {
    static MstxMgr instance;
    return instance;
  }

  void Mark(const char *message, void *stream);
  uint64_t RangeStart(const char *message, void *stream);
  void RangeEnd(uint64_t id);

  mstxDomainHandle_t DomainCreate(const char *name);
  void DomainDestroy(mstxDomainHandle_t domain);
  void DomainMark(mstxDomainHandle_t domain, const char *message, void *stream);
  uint64_t DomainRangeStart(mstxDomainHandle_t domain, const char *message, void *stream);
  void DomainRangeEnd(mstxDomainHandle_t domain, uint64_t msRangeId);

  static void MarkImpl(const char *message, void *stream, mstxDomainHandle_t domain);
  static void RangeStartImpl(const char *message, void *stream, uint64_t msRangeId, mstxDomainHandle_t domain);
  static void RangeEndImpl(uint64_t msRangeId, mstxDomainHandle_t domain);

  void Enable();
  void Disable();
  bool IsEnable();

  inline bool GetRangeId() { return msRangeId_++; }

 private:
  void RunMark(const char *message, void *stream, mstxDomainHandle_t domain = nullptr);
  uint64_t RunRangeStart(const char *message, void *stream, mstxDomainHandle_t domain = nullptr);
  void RunRangeEnd(uint64_t msRangeId, mstxDomainHandle_t domain = nullptr);
  static void DispatchMarkTask(const char *message, void *stream, mstxDomainHandle_t domain);
  static void DispatchRangeStartTask(const char *message, void *stream, uint64_t msRangeId, mstxDomainHandle_t domain);
  static void DispatchRangeEndTask(uint64_t msRangeId, mstxDomainHandle_t domain);

 private:
  bool IsProfEnable();
  bool IsMsptiEnable();
  bool IsMsptiEnableImpl();

 private:
  std::atomic<bool> isEnable_{false};
  std::atomic<uint64_t> msRangeId_{1};
  std::mutex idStreamsMtx_;
  std::unordered_set<int> msRangeIdsWithStream_;

  bool isSupportMstx_{false};
  bool isSupportMstxDomain_{false};
};

class MstxFrontendTask : public runtime::AsyncTask {
 public:
  MstxFrontendTask(std::function<void(void)> run_func, MstxTaskType type)
      : runtime::AsyncTask(runtime::kFrontendTask), run_func_(std::move(run_func)), type_(type) {}
  ~MstxFrontendTask() override = default;
  void Run() override;

 private:
  std::function<void(void)> run_func_;
  MstxTaskType type_;
};

class MstxDeviceTask : public runtime::AsyncTask {
 public:
  MstxDeviceTask(std::function<void(void)> run_func, MstxTaskType type)
      : runtime::AsyncTask(runtime::kDeviceOpTask), run_func_(std::move(run_func)), type_(type) {}
  ~MstxDeviceTask() override = default;
  void Run() override;

 private:
  std::function<void(void)> run_func_;
  MstxTaskType type_;
};

std::string GetMstxHcomMsg(const std::string &opName, uint64_t dataCnt, HcclDataType dataType, HcclComm comm,
                           size_t streamId, uint32_t srcRank, uint32_t destRank);
mstxDomainHandle_t GetDomainByName(const std::string &domainName);

#define MSTX_START(rangeId, opName, dataType, dataCnt, comm, stream, domainName, srcRank, destRank)                \
  do {                                                                                                             \
    if (mindspore::profiler::ascend::MstxMgr::GetInstance().IsEnable()) {                                          \
      size_t streamId = mindspore::device::ascend::AscendStreamMng::GetInstance().GetStreamId(stream);             \
      rangeId = mindspore::profiler::ascend::MstxMgr::GetInstance().GetRangeId();                                  \
      auto txMsg =                                                                                                 \
        mindspore::profiler::ascend::GetMstxHcomMsg(opName, dataCnt, dataType, comm, streamId, srcRank, destRank); \
      auto domainHandle = mindspore::profiler::ascend::GetDomainByName(domainName);                                \
      mindspore::profiler::ascend::MstxMgr::RangeStartImpl(txMsg.c_str(), stream, rangeId, domainHandle);          \
    }                                                                                                              \
  } while (0);

// Match MSRX_START to use.
#define MSTX_END(rangeId, domainName)                                               \
  do {                                                                              \
    if (mindspore::profiler::ascend::MstxMgr::GetInstance().IsEnable()) {           \
      auto domianHandle = mindspore::profiler::ascend::GetDomainByName(domainName); \
      mindspore::profiler::ascend::MstxMgr::RangeEndImpl(rangeId, domianHandle);    \
    }                                                                               \
  } while (0);

#define MSTX_START_NOT_COMM(rangeId, message, stream, domainName)                                   \
  do {                                                                                              \
    if (mindspore::profiler::ascend::MstxMgr::GetInstance().IsEnable()) {                           \
      rangeId = mindspore::profiler::ascend::MstxMgr::GetInstance().GetRangeId();                   \
      auto domainHandle = mindspore::profiler::ascend::GetDomainByName(domainName);                 \
      mindspore::profiler::ascend::MstxMgr::RangeStartImpl(message, stream, rangeId, domainHandle); \
    }                                                                                               \
  } while (0);

// Match MSTX_START_NOT_COMM to use.
#define MSTX_END_NOT_COMM(rangeId, domainName)                                      \
  do {                                                                              \
    if (mindspore::profiler::ascend::MstxMgr::GetInstance().IsEnable()) {           \
      auto domianHandle = mindspore::profiler::ascend::GetDomainByName(domainName); \
      mindspore::profiler::ascend::MstxMgr::RangeEndImpl(rangeId, domianHandle);    \
    }                                                                               \
  } while (0);

}  // namespace ascend
}  // namespace profiler
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_HAL_PROFILER_MSTX_MSTXMGR_H_
