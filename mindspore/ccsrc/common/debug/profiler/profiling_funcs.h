#ifndef LCAL_PROFILING_FUNCS_H_
#define LCAL_PROFILING_FUNCS_H_

#include <vector>
#include "toolchain/prof_api.h"
#include "toolchain/prof_common.h"

namespace mindspore {
namespace profiler {
namespace ascend {
class ProfilingFuncs {
 public:
  ProfilingFuncs();
  ~ProfilingFuncs();
  int32_t AsdReportApi(uint32_t agingFlag, const MsprofApi *api) const;
  uint64_t AsdSysCycleTime() const;
  uint64_t AsdGetHashId(const char *hashInfo, size_t length) const;
  uint64_t AsdGetHashId(const char *hashInfo, size_t length, uint64_t lcalType, size_t nodeId);
  int32_t AsdReportAdditionalInfo(uint32_t agingFlag, const void *data, uint32_t length) const;
  void Init(uint64_t lcalType, uint64_t kernelCount);

 private:
  std::vector<std::vector<uint64_t>> kernelNameHashCache_;
};
}  // namespace ascend
}  // namespace profiler
}  // namespace mindspore
#endif