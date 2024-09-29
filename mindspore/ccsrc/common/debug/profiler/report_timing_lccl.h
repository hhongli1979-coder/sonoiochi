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
#ifndef REPORT_TIMING_H_
#define REPORT_TIMING_H_
#include <syscall.h>
#include "singleton.h"
#include "profiling_funcs.h"
#include "utils/ms_utils.h"

namespace mindspore {
namespace profiler {
namespace ascend {

class LcalReportTiming {
 public:
  LcalReportTiming(const char *opName, bool typeMix = false) : opName_(opName), typeMix_(typeMix) {
    MS_LOG(WARNING) << "START LcalReportTiming!";
    nameLen_ = strlen(opName);
    nameHash_ = GetSingleton<ProfilingFuncs>().AsdGetHashId(opName, nameLen_);
    beginTime_ = GetSingleton<ProfilingFuncs>().AsdSysCycleTime();
  }

  ~LcalReportTiming() {
    MS_LOG(WARNING) << "START ~LcalReportTiming!";
    int32_t tid = static_cast<int32_t>(syscall(SYS_gettid));
    tid_ = tid;
    if (tid_ == -1) {
      MS_LOG(WARNING) << "~LcalReportTiming() tid_ == -1";
      return;
    }
    ReportLaunchInfo();
    MS_LOG(WARNING) << "~LcalReportTiming() ReportLaunchInfo()";
    if (typeMix_) {
      ReportContextInfo();
      MS_LOG(WARNING) << "~LcalReportTiming() ReportContextInfo()";
    }
  }

  void ReportLaunchInfo() const {
    const uint64_t eTime = GetSingleton<ProfilingFuncs>().AsdSysCycleTime();

    MsprofApi info = {MSPROF_REPORT_DATA_MAGIC_NUM,
                      MSPROF_REPORT_NODE_LEVEL,
                      MSPROF_REPORT_NODE_LAUNCH_TYPE,
                      static_cast<uint32_t>(tid_),
                      0,
                      beginTime_,
                      eTime,
                      nameHash_};
    auto ret = GetSingleton<ProfilingFuncs>().AsdReportApi(true, &info);
    if (ret != 0) {
      MS_LOG(ERROR) << "AsdReportApi error! code: " << ret << " name: " << opName_;
    }
  }

  void ReportContextInfo() const {
    MsprofAdditionalInfo additionalInfo = {};
    additionalInfo.magicNumber = MSPROF_REPORT_DATA_MAGIC_NUM;
    additionalInfo.level = MSPROF_REPORT_NODE_LEVEL;
    additionalInfo.type = MSPROF_REPORT_NODE_CONTEXT_ID_INFO_TYPE;
    additionalInfo.timeStamp = beginTime_ + 1;
    additionalInfo.threadId = static_cast<uint32_t>(tid_);
    additionalInfo.dataLen = sizeof(MsprofContextIdInfo);

    MsprofContextIdInfo info = {};
    info.opName = nameHash_;
    info.ctxIdNum = 1;
    info.ctxIds[0] = 0;

    int ret = memcpy_s(additionalInfo.data, MSPROF_ADDTIONAL_INFO_DATA_LENGTH, &info, sizeof(MsprofContextIdInfo));
    if (ret != EOK) {
      MS_LOG(ERROR) << "memcpy_s Error! Error Code: " << ret;
    }

    auto retReport = GetSingleton<ProfilingFuncs>().AsdReportAdditionalInfo(
      static_cast<uint32_t>(true), static_cast<void *>(&additionalInfo),
      static_cast<uint32_t>(sizeof(MsprofAdditionalInfo)));
    if (retReport != 0) {
      MS_LOG(ERROR) << "AsdReportAdditionalInfo error! Name: " << opName_;
    }
  }

 private:
  uint64_t beginTime_ = 0;
  const char *opName_ = nullptr;
  size_t nameLen_ = 0;
  uint64_t nameHash_ = 0;
  bool typeMix_ = false;
  long tid_ = 0;
};
}  // namespace ascend
}  // namespace profiler
}  // namespace mindspore
#endif  // REPORT_TIMING_H_
