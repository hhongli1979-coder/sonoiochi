#include "profiling_funcs.h"
#include "utils/ms_utils.h"

namespace mindspore {
namespace profiler {
namespace ascend {
constexpr int LCAL_TYPE_MAX = 200;

ProfilingFuncs::ProfilingFuncs() { kernelNameHashCache_.resize(static_cast<uint64_t>(LCAL_TYPE_MAX)); }

ProfilingFuncs::~ProfilingFuncs() {}

void ProfilingFuncs::Init(uint64_t lcalType, uint64_t kernelCount) {
  if (kernelNameHashCache_.at(lcalType).empty()) {
    kernelNameHashCache_.at(lcalType).resize(kernelCount);
  }
}

int32_t ProfilingFuncs::AsdReportApi(uint32_t agingFlag, const MsproApi *api) const {
  return MsprofReportApi(agingFlag, api);
}

uint64_t ProfilingFuncs::AsdSysCycleTime() const { return MsprofSysCycleTime(); }

uint64_t ProfilingFuncs::AsdGetHashId(const char *hashInfo, size_t length) const {
  return MsprofGetHashId(hashInfo, length);
}

int32_t ProfilingFuncs::AsdReportAdditionalInfo(uint32_t agingFlag, const void *data, uint32_t length) const {
  MS_LOG(INFO) << "AsdReportAdditionalInfo start!";
  return MsprofReportAdditionalInfo(agingFlag, data, length);
}

uint64_t ProfilingFuncs::AsdGetHashId(const char *hashInfo, size_t length, uint64_t lcalType, size_t nodeId) {
  if (static_cast<uint64_t>(nodeId) < kernelNameHashCache_.at(lcalType).size()) {
    auto hashId = kernelNameHashCache_.at(lcalType).at(nodeId);
    if (hashId != 0) {
      return hashId;
    }
  }

  auto hashId = MsprofGetHashId(hashInfo, length);

  if (static_cast<uint64_t>(nodeId) < kernelNameHashCache_.at(lcalType).size()) {
    kernelNameHashCache_.at(lcalType).at(nodeId) = hashId;
  }

  return hashId;
}
}  // namespace ascend
}  // namespace profiler
}  // namespace mindspore
