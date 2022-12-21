/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2021. All rights reserved.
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
<<<<<<< HEAD
#include "cpu_kernel/common/device_cpu_kernel.h"

#include <string>

#include "aicpu_sharder/aicpu_context.h"
#include "cce/aicpu_engine_struct.h"
#include "cce/fwk_adpt_struct.h"
#include "cpu_kernel/common/cpu_kernel_cache.h"
#include "plugin/device/ascend/kernel/aicpu/aicpu_util.h"
#include "mindspore/ccsrc/plugin/device/ascend/kernel/aicpu/aicpu_ops/common/kernel_log.h"
#include "cpu_kernel/common/session_cache.h"
#include "cpu_kernel/common/status.h"

=======
#include "device_cpu_kernel.h"

#include "aicpu_context.h"
#include "cce/aicpu_engine_struct.h"
#include "cce/fwk_adpt_struct.h"
#include "cpu_kernel_cache.h"
#include "kernel_log.h"
#include "session_cache.h"
#include "status.h"

using namespace aicpu;
>>>>>>> ebb03971ed (add cpu_kernel base.)
namespace {
// max param len limit 10k.
constexpr uint32_t kMaxParamLen = 10240;
// max extend info len limit 20k.
constexpr uint32_t kMaxExtendLen = 20480;
<<<<<<< HEAD
const char kContextKeyStreamId[] = "streamId";

uint32_t ParseExtSessionInfo(aicpu::AicpuParamHead *param_head, SessionInfo **session) {
  KERNEL_LOG_INFO("Parse extend session info begin.");
  uint32_t offset = 0;
  aicpu::FWKAdapter::ExtInfo *ext_info = nullptr;
  char *ext_info_buf = reinterpret_cast<char *>(static_cast<uintptr_t>(param_head->extInfoAddr));
  while (offset + sizeof(aicpu::FWKAdapter::ExtInfo) <= param_head->extInfoLength) {
    ext_info = reinterpret_cast<aicpu::FWKAdapter::ExtInfo *>(ext_info_buf + offset);
=======
const std::string kContextKeyStreamId = "streamId";

uint32_t ParseExtSessionInfo(AicpuParamHead *param_head, SessionInfo *&session) {
  KERNEL_LOG_INFO("Parse extend session info begin.");
  uint32_t offset = 0;
  FWKAdapter::ExtInfo *ext_info = nullptr;
  char *ext_info_buf = reinterpret_cast<char *>(static_cast<uintptr_t>(param_head->extInfoAddr));
  while (offset + sizeof(FWKAdapter::ExtInfo) <= param_head->extInfoLength) {
    ext_info = reinterpret_cast<FWKAdapter::ExtInfo *>(ext_info_buf + offset);
>>>>>>> ebb03971ed (add cpu_kernel base.)
    if (ext_info == nullptr) {
      KERNEL_LOG_ERROR(
        "Extend info is nullptr, extend info length[%u], extend info "
        "offset[%u].",
        param_head->extInfoLength, offset);
<<<<<<< HEAD
      return aicpu::KERNEL_STATUS_PARAM_INVALID;
    }

    if (ext_info->infoType == aicpu::FWKAdapter::FWK_ADPT_EXT_SESSION_INFO) {
=======
      return KERNEL_STATUS_PARAM_INVALID;
    }

    if (ext_info->infoType == FWKAdapter::FWK_ADPT_EXT_SESSION_INFO) {
>>>>>>> ebb03971ed (add cpu_kernel base.)
      auto need_len = sizeof(SessionInfo);
      if (ext_info->infoLen != need_len) {
        KERNEL_LOG_ERROR(
          "Parse extend session info failed, as info length must be "
          "[%zu], but %u.",
          sizeof(SessionInfo), ext_info->infoLen);
<<<<<<< HEAD
        return aicpu::KERNEL_STATUS_PARAM_INVALID;
      }

      *session = reinterpret_cast<SessionInfo *>(ext_info->infoMsg);
=======
        return KERNEL_STATUS_PARAM_INVALID;
      }

      session = reinterpret_cast<SessionInfo *>(ext_info->infoMsg);
>>>>>>> ebb03971ed (add cpu_kernel base.)
      KERNEL_LOG_INFO("Parse extend session info success.");
    }

    // not overflow
<<<<<<< HEAD
    offset += aicpu::FWKAdapter::kExtInfoHeadSize;
=======
    offset += FWKAdapter::kExtInfoHeadSize;
>>>>>>> ebb03971ed (add cpu_kernel base.)
    offset += ext_info->infoLen;
  }

  KERNEL_LOG_INFO("Parse extend session info end.");
<<<<<<< HEAD
  return aicpu::KERNEL_STATUS_OK;
=======
  return KERNEL_STATUS_OK;
>>>>>>> ebb03971ed (add cpu_kernel base.)
}
}  // namespace

extern "C" {
__attribute__((visibility("default"))) uint32_t RunCpuKernel(void *param) {
  KERNEL_LOG_INFO("RunCpuKernel C begin");
  if (param == nullptr) {
    KERNEL_LOG_ERROR("Param is null.");
<<<<<<< HEAD
    return aicpu::KERNEL_STATUS_PARAM_INVALID;
  }

  // parse param_len
  aicpu::AicpuParamHead *param_head = static_cast<aicpu::AicpuParamHead *>(param);
  if ((param_head->length < sizeof(aicpu::AicpuParamHead)) || (param_head->length > kMaxParamLen) ||
=======
    return KERNEL_STATUS_PARAM_INVALID;
  }

  // parse param_len
  AicpuParamHead *param_head = static_cast<AicpuParamHead *>(param);
  if ((param_head->length < sizeof(AicpuParamHead)) || (param_head->length > kMaxParamLen) ||
>>>>>>> ebb03971ed (add cpu_kernel base.)
      (param_head->extInfoLength > kMaxExtendLen)) {
    KERNEL_LOG_ERROR(
      "Param length[%u] not in [%zu, %u] or extend info length[%u] is "
      "greater "
      "than the limit[%u].",
<<<<<<< HEAD
      param_head->length, sizeof(aicpu::AicpuParamHead), kMaxParamLen, param_head->extInfoLength, kMaxExtendLen);
    return aicpu::KERNEL_STATUS_PARAM_INVALID;
  }

  SessionInfo *session = nullptr;
  uint32_t ret = ParseExtSessionInfo(param_head, &session);
  if (ret != aicpu::KERNEL_STATUS_OK) {
=======
      param_head->length, sizeof(AicpuParamHead), kMaxParamLen, param_head->extInfoLength, kMaxExtendLen);
    return KERNEL_STATUS_PARAM_INVALID;
  }

  SessionInfo *session = nullptr;
  uint32_t ret = ParseExtSessionInfo(param_head, session);
  if (ret != KERNEL_STATUS_OK) {
>>>>>>> ebb03971ed (add cpu_kernel base.)
    return ret;
  }

  if (session == nullptr) {
    KERNEL_LOG_INFO("RunCpuKernel directly.");
<<<<<<< HEAD
    aicpu::CpuKernelCache cache;
=======
    CpuKernelCache cache;
>>>>>>> ebb03971ed (add cpu_kernel base.)
    cache.Init(false);
    return cache.RunKernel(param);
  }

  std::string stream_id_value = "0";
<<<<<<< HEAD
  auto status = aicpu::GetThreadLocalCtx(kContextKeyStreamId, &stream_id_value);
  if (status != aicpu::AICPU_ERROR_NONE) {
    KERNEL_LOG_ERROR("GetThreadLocalCtx failed, ret[%d].", status);
    return aicpu::KERNEL_STATUS_INNER_ERROR;
=======
  auto status = GetThreadLocalCtx(kContextKeyStreamId, &stream_id_value);
  if (status != AICPU_ERROR_NONE) {
    KERNEL_LOG_ERROR("GetThreadLocalCtx failed, ret[%d].", status);
    return KERNEL_STATUS_INNER_ERROR;
>>>>>>> ebb03971ed (add cpu_kernel base.)
  }
  uint64_t stream_id = atoi(stream_id_value.c_str());
  KERNEL_LOG_INFO(
    "RunCpuKernel from cache, stream id[%lu], session id[%lu], session "
    "flag[%d].",
    stream_id, session->sessionId, session->sessFlag);
<<<<<<< HEAD
  return aicpu::SessionCache<aicpu::CpuCacheData>::Instance().RunKernel<aicpu::CpuKernelCache>(
    param, session->sessionId, stream_id, session->sessFlag);
}

__attribute__((visibility("default"))) uint32_t RunCpuKernelWithBlock(void *param, struct BlkDimInfo *blkdim_info) {
  if (param == nullptr || blkdim_info == nullptr) {
    KERNEL_LOG_ERROR("Param is null.");
    return aicpu::KERNEL_STATUS_PARAM_INVALID;
  }
  KERNEL_LOG_INFO("RunCpuKernelWithBlock C begin. blockid[%u], blockdim[%u].", blkdim_info->blockId,
                  blkdim_info->blockNum);

  // parse param_len
  aicpu::AicpuParamHead *param_head = static_cast<aicpu::AicpuParamHead *>(param);
  if ((param_head->length < sizeof(aicpu::AicpuParamHead)) || (param_head->length > kMaxParamLen) ||
=======
  return SessionCache<CpuCacheData>::Instance().RunKernel<CpuKernelCache>(param, session->sessionId, stream_id,
                                                                          session->sessFlag);
}

__attribute__((visibility("default"))) uint32_t RunCpuKernelWithBlock(void *param, struct BlkDimInfo *blkdim_info) {
  KERNEL_LOG_INFO("RunCpuKernelWithBlock C begin. blockid[%u], blockdim[%u].", blkdim_info->blockId,
                  blkdim_info->blockNum);
  if (param == nullptr || blkdim_info == nullptr) {
    KERNEL_LOG_ERROR("Param is null.");
    return KERNEL_STATUS_PARAM_INVALID;
  }

  // parse param_len
  AicpuParamHead *param_head = static_cast<AicpuParamHead *>(param);
  if ((param_head->length < sizeof(AicpuParamHead)) || (param_head->length > kMaxParamLen) ||
>>>>>>> ebb03971ed (add cpu_kernel base.)
      (param_head->extInfoLength > kMaxExtendLen)) {
    KERNEL_LOG_ERROR(
      "Param length[%u] not in [%zu, %u] or extend info length[%u] is "
      "greater "
      "than the limit[%u].",
<<<<<<< HEAD
      param_head->length, sizeof(aicpu::AicpuParamHead), kMaxParamLen, param_head->extInfoLength, kMaxExtendLen);
    return aicpu::KERNEL_STATUS_PARAM_INVALID;
  }

  SessionInfo *session = nullptr;
  uint32_t ret = ParseExtSessionInfo(param_head, &session);
  if (ret != aicpu::KERNEL_STATUS_OK) {
=======
      param_head->length, sizeof(AicpuParamHead), kMaxParamLen, param_head->extInfoLength, kMaxExtendLen);
    return KERNEL_STATUS_PARAM_INVALID;
  }

  SessionInfo *session = nullptr;
  uint32_t ret = ParseExtSessionInfo(param_head, session);
  if (ret != KERNEL_STATUS_OK) {
>>>>>>> ebb03971ed (add cpu_kernel base.)
    return ret;
  }

  if (session == nullptr) {
    KERNEL_LOG_INFO("RunCpuKernelWithBlock directly.");
<<<<<<< HEAD
    aicpu::CpuKernelCache cache;
=======
    CpuKernelCache cache;
>>>>>>> ebb03971ed (add cpu_kernel base.)
    cache.Init(false);
    return cache.RunCpuKernelWithBlock(param, blkdim_info);
  }

  std::string stream_id_value = "0";
<<<<<<< HEAD
  auto status = aicpu::GetThreadLocalCtx(kContextKeyStreamId, &stream_id_value);
  if (status != aicpu::AICPU_ERROR_NONE) {
    KERNEL_LOG_ERROR("GetThreadLocalCtx failed, ret[%d].", status);
    return aicpu::KERNEL_STATUS_INNER_ERROR;
=======
  auto status = GetThreadLocalCtx(kContextKeyStreamId, &stream_id_value);
  if (status != AICPU_ERROR_NONE) {
    KERNEL_LOG_ERROR("GetThreadLocalCtx failed, ret[%d].", status);
    return KERNEL_STATUS_INNER_ERROR;
>>>>>>> ebb03971ed (add cpu_kernel base.)
  }
  uint64_t stream_id = atoi(stream_id_value.c_str());
  KERNEL_LOG_INFO(
    "RunCpuKernel from cache, stream id[%lu], session id[%lu], session "
    "flag[%d].",
    stream_id, session->sessionId, session->sessFlag);
<<<<<<< HEAD
  return aicpu::SessionCache<aicpu::CpuCacheData>::Instance().RunCpuKernelWithBlock<aicpu::CpuKernelCache>(
=======
  return SessionCache<CpuCacheData>::Instance().RunCpuKernelWithBlock<CpuKernelCache>(
>>>>>>> ebb03971ed (add cpu_kernel base.)
    param, session->sessionId, stream_id, session->sessFlag, blkdim_info);
}
}
