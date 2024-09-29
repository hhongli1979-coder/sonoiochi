#include <cstring>
#include <string>
#include <unistd.h>
#include <syscall.h>
#include "singleton.h"
#include "algorithm"
#include "toolchain/prof_api.h"
#include "profiling_funcs.h"
#include "lcal_types.h"
#include "utils/ms_utils.h"
#include "report_profiling.h"

using namespace std;

namespace mindspore {
namespace profiler {
namespace ascend {
constexpr uint32_t K_TENSOR_INFO_BYTES = 44UL;
constexpr uint32_t K_TENSOR_INFO_BYTES_WITH_CAP = 56U;

int32_t GetCurrentThreadId() {
  int32_t tid = static_cast<int32_t>(syscall(SYS_gettid));
  if (tid == -1) {
    MS_LOG(ERROR) << "get tid failed, errno: " << errno;
  }
  return tid;
}

void ReportLaunchInfo(const uint64_t beginTime, const uint64_t nameHash) {
  MsprofApi info = {};
  info.type = MSPROF_REPORT_NODE_LAUNCH_TYPE;
  info.itemId = nameHash;
  info.level = MSPROF_REPORT_NODE_LEVEL;
  const uint64_t endTime = GetSingleton<ProfilingFuncs>().AsdSyscycleTime();
  long tid = GetCurrentThreadId();
  if (tid == -1) {
    return;
  }
  info.threadId = static_cast<uint32_t>(tid);
  info.beginTime = beginTime;
  info.endTime = endTime;
  info.magicNumber = MSPROF_REPORT_DATA_MAGIC_NUM;
  info.reserve = 0;
  auto ret = GetSingleton<ProfilingFuncs>().AsdReportApi(true, &info);
  if (ret != 0) {
    MS_LOG(ERROR) << "ReportLaunchInfo error!";
  }
}

void ReportCompactInfo(const uint64_t timeStamp, const uint64_t nameHash, MsprofGeTaskType taskType, int64_t blockDim) {
  Ms profCompactInfo nodeBasicInfo = {};
  auto &profNodeBasicInfo = nodeBasicInfo.data.nodeBasicInfo;
  profNodeBasicInfo.opName = nameHash;
  profNodeBasicInfo.opType = nameHash;
  profNodeBasicInfo.taskType = taskType;
  constexpr uint32_t constTwo = 2U;
  blockDim = ((blockDim & 0x0000FFFU) | (constTwo << 16U));
  profNodeBasicInfo.blockDim = blockDim;
  nodeBasicInfo.level = static_cast<uint16_t>(MSPROF_REPORT_NODE_LEVEL);
  nodeBasicInfo.type = MSPROF_REPORT_NODE_BASIC_INFO_TYPE;
  nodeBasicInfo.timeStamp = timeStamp;
  long tid = GetCurrentThreadId();
  if (tid == -1) {
    return;
  }
  nodeBasicInfo.threadId = static_cast<uint32_t>(tid);
  auto ret = MsprofReportCompactInfo(static_cast<uint32_t>(true), static_cast<void *>(&nodeBasicInfo),
                                     static_cast<uint32_t>(sizeof(MsprofCompactInfo)));
  if (ret != 0) {
    MS_LOG(ERROR) << "ReportAdditionalInfo error!";
  }
}

void BuildAdditionalInfo(const uint64_t nameHash, MsprofAdditionalInfo &additionInfo, MsprofGeTaskType taskType) {
  additionInfo.level = MSPROF_REPORT_NODE_LEVEL;
  long tid = GetCurrentThreadId();
  if (tid == -1) {
    return;
  }
  additionInfo.threadId = static_cast<uint32_t>(tid);
  int nTensor = 0;
  additionInfo.dataLen = K_TENSOR_INFO_BYTES_WITH_CAP + (nTensor - 1) * K_TENSOR_INFO_BYTES;

  if (taskType == MSPROF_GE_TASK_MIX_AIC || MSPROF_GE_TASK_TYPE_MIX_AIC == MSPROF_GE_TASK_TYPE_MIX_AIV) {
    additionalInfo.type = MSPROF_REPORT_NODE_CONTEXT_ID_INFO_TYPE;
    auto contextData = reinterpret_cast<MsprofContextIdInfo *>(additionalInfo.data);
    contextData->opName = nameHash;
    contextData->ctxIdNum = -1;
    contextData->ctxIds[0] = 0;
  } else {
    additionalInfo.type = MSPROF_REPORT_NODE_TENSOR_INFO_TYPE;

    auto profTensorData = reinterpret_cast<MsprofTensorInfo *>(additionalInfo.data);
    profTensorData->opName = nameHash;
    profTensorData->tensorNum = 0;
  }
}

void DoReportAdditionalInfo(MsprofAdditionalInfo &additionInfo) {
  auto ret = MsprofReportAdditionalInfo(static_cast<uint32_t>(true), &additionInfo,
                                        static_cast<uint32_t>(sizeof(MsprofAdditionalInfo)));
  if (ret != 0) {
    MS_LOG(ERROR) << "DoReportAdditionalInfo error!";
  }
}

void ReportAdditionalInfo(const uint64_t timeStamp, const uint64_t nameHash, MsprofGeTaskType taskType) {
  MsprofAdditionalInfo remainTensorInfo = {};
  remainTensorInfo.timeStamp = timeStamp;
  BuildAdditionalInfo(nameHash, remainTensorInfo, taskType);
  DoReportAdditionalInfo(remainTensorInfo);
}

bool EnableProfiling() {
  if (getenv("PROFILER_SAMPLECONFIG")) {
    return true;
  }
  const char *pytorchProfiling = getenv("PYTORCH_PROFILING_ENABLE");
  if (pytorchProfiling && (string(pytorchProfiling) == "1" || string(pytorchProfiling) == "true")) {
    return true;
  }
  return false;
}

void ReportProfiling(const uint64_t beginTime, LcalType lcalType, size_t nodeId, MsprofGeTaskType taskType,
                     int64_t blockDim) {
  if (EnableProfiling()) {
    const char *opName = LCAL_TYPE2NAME.at(lcalType).c_str();
    const size_t nameLen = strlen(opName);
    const uint64_t nameHash =
      GetSingleton<ProfilingFuncs>().AsdGetHashId(opName, nameLen, static_cast<int64_t>(lcalType), nodeId);
    ReportLaunchInfo(beginTime, nameHash);
    ReportCompactInfo(beginTime + 1, nameHash, taskType, blockDim);
    ReportAdditionalInfo(beginTime + 1, nameHash, taskType);
  }
}
}  // namespace ascend
}  // namespace profiler
}  // namespace mindspore
