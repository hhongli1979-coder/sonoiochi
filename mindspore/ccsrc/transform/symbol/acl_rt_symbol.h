/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_TRANSFORM_SYMBOL_ACL_RT_SYMBOL_H_
#define MINDSPORE_CCSRC_TRANSFORM_SYMBOL_ACL_RT_SYMBOL_H_
#include <string>
#include "acl/acl_rt.h"
#include "utils/dlopen_macro.h"

namespace mindspore {
namespace transform {
ORIGIN_METHOD_WITH_SIMU_CREATE(aclrtCreateContext, aclError, aclrtContext, aclrtContext *, int32_t)
ORIGIN_METHOD_WITH_SIMU_CREATE0(aclrtCreateEvent, aclError, aclrtEvent, aclrtEvent *)
ORIGIN_METHOD_WITH_SIMU_CREATE(aclrtCreateEventWithFlag, aclError, aclrtEvent, aclrtEvent *, uint32_t)
ORIGIN_METHOD_WITH_SIMU_CREATE(aclrtCreateStreamWithConfig, aclError, aclrtStream, aclrtStream *, uint32_t, uint32_t)
ORIGIN_METHOD_WITH_SIMU(aclrtDestroyContext, aclError, aclrtContext)
ORIGIN_METHOD_WITH_SIMU(aclrtDestroyEvent, aclError, aclrtEvent)
ORIGIN_METHOD_WITH_SIMU(aclrtDestroyStream, aclError, aclrtStream)
ORIGIN_METHOD_WITH_SIMU(aclrtEventElapsedTime, aclError, float *, aclrtEvent, aclrtEvent)
ORIGIN_METHOD_WITH_SIMU(aclrtFree, aclError, void *)
ORIGIN_METHOD_WITH_SIMU(aclrtFreeHost, aclError, void *)
ORIGIN_METHOD_WITH_SIMU_CREATE0(aclrtGetCurrentContext, aclError, aclrtContext, aclrtContext *)
ORIGIN_METHOD_WITH_SIMU_CREATE0(aclrtGetDevice, aclError, int32_t, int32_t *)
ORIGIN_METHOD_WITH_SIMU_CREATE0(aclrtGetDeviceCount, aclError, uint32_t, uint32_t *)
ORIGIN_METHOD_WITH_SIMU(aclrtGetDeviceIdFromExceptionInfo, uint32_t, const aclrtExceptionInfo *)
ORIGIN_METHOD_WITH_SIMU(aclrtGetErrorCodeFromExceptionInfo, uint32_t, const aclrtExceptionInfo *)
ORIGIN_METHOD_WITH_SIMU(aclrtGetMemInfo, aclError, aclrtMemAttr, size_t *, size_t *)
ORIGIN_METHOD_WITH_SIMU(aclrtGetRunMode, aclError, aclrtRunMode *)
ORIGIN_METHOD_WITH_SIMU(aclrtGetStreamIdFromExceptionInfo, uint32_t, const aclrtExceptionInfo *)
ORIGIN_METHOD_WITH_SIMU(aclrtGetTaskIdFromExceptionInfo, uint32_t, const aclrtExceptionInfo *)
ORIGIN_METHOD_WITH_SIMU(aclrtGetThreadIdFromExceptionInfo, uint32_t, const aclrtExceptionInfo *)
ORIGIN_METHOD_WITH_SIMU(aclrtLaunchCallback, aclError, aclrtCallback, void *, aclrtCallbackBlockType, aclrtStream)
ORIGIN_METHOD_WITH_SIMU(aclrtMalloc, aclError, void **, size_t, aclrtMemMallocPolicy)
ORIGIN_METHOD_WITH_SIMU(aclrtMallocHost, aclError, void **, size_t)
ORIGIN_METHOD_WITH_SIMU(aclrtMemcpy, aclError, void *, size_t, const void *, size_t, aclrtMemcpyKind)
ORIGIN_METHOD_WITH_SIMU(aclrtMemcpyAsync, aclError, void *, size_t, const void *, size_t, aclrtMemcpyKind, aclrtStream)
ORIGIN_METHOD_WITH_SIMU(aclrtMemset, aclError, void *, size_t, int32_t, size_t)
ORIGIN_METHOD_WITH_SIMU(aclrtProcessReport, aclError, int32_t)
ORIGIN_METHOD_WITH_SIMU(aclrtQueryEventStatus, aclError, aclrtEvent, aclrtEventRecordedStatus *)
ORIGIN_METHOD_WITH_SIMU(aclrtRecordEvent, aclError, aclrtEvent, aclrtStream)
ORIGIN_METHOD_WITH_SIMU(aclrtResetDevice, aclError, int32_t)
ORIGIN_METHOD_WITH_SIMU(aclrtResetEvent, aclError, aclrtEvent, aclrtStream)
ORIGIN_METHOD_WITH_SIMU(aclrtSetCurrentContext, aclError, aclrtContext)
ORIGIN_METHOD_WITH_SIMU(aclrtSetDevice, aclError, int32_t)
ORIGIN_METHOD_WITH_SIMU(aclrtSetDeviceSatMode, aclError, aclrtFloatOverflowMode)
ORIGIN_METHOD_WITH_SIMU(aclrtSetExceptionInfoCallback, aclError, aclrtExceptionInfoCallback)
ORIGIN_METHOD_WITH_SIMU(aclrtSetOpExecuteTimeOut, aclError, uint32_t)
ORIGIN_METHOD_WITH_SIMU(aclrtSetOpWaitTimeout, aclError, uint32_t)
ORIGIN_METHOD_WITH_SIMU(aclrtSetStreamFailureMode, aclError, aclrtStream, uint64_t)
ORIGIN_METHOD_WITH_SIMU(aclrtStreamQuery, aclError, aclrtStream, aclrtStreamStatus *)
ORIGIN_METHOD_WITH_SIMU(aclrtStreamWaitEvent, aclError, aclrtStream, aclrtEvent)
ORIGIN_METHOD_WITH_SIMU(aclrtSubscribeReport, aclError, uint64_t, aclrtStream)
ORIGIN_METHOD_WITH_SIMU(aclrtSynchronizeEvent, aclError, aclrtEvent)
ORIGIN_METHOD_WITH_SIMU(aclrtSynchronizeStream, aclError, aclrtStream)
ORIGIN_METHOD_WITH_SIMU(aclrtSynchronizeStreamWithTimeout, aclError, aclrtStream, int32_t)
ORIGIN_METHOD_WITH_SIMU(aclrtGetSocName, const char *)

void LoadAclRtApiSymbol(const std::string &ascend_path);
void LoadSimulationRtApi();
}  // namespace transform
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_TRANSFORM_SYMBOL_ACL_RT_SYMBOL_H_
