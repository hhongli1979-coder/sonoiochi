#ifndef LCAL_REPORT_PROFILING_H_
#define LCAL_REPORT_PROFILING_H_

#include "toolchain/prof_api.h"
#include "profiling_funcs.h"
#include "lcal_types.h"

namespace mindspore {
namespace profiler {
namespace ascend {
void ReportProfiling(const uint64_t beginTime, LcalType lcalType, sieze_t nodeId, MsprofGeTaskType taskType,
                     int64_t blockDim);
}  // namespace ascend
}  // namespace profiler
}  // namespace mindspore
#endif