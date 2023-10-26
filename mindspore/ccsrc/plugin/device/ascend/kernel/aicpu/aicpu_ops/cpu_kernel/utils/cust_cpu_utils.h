/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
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
#ifndef AICPU_CUST_CPU_UTILS_H
#define AICPU_CUST_CPU_UTILS_H

#define CUST_AICPU_LOGD(workspace_info, fmt, ...)                                                                     \
  CustCpuKernelUtils::CustLogDebug(workspace_info, "[%s:%d][%s:%d]:" fmt, __FILE__, __LINE__, __FUNCTION__, __LINE__, \
                                   ##__VA_ARGS__)
#define CUST_AICPU_LOGI(workspace_info, fmt, ...)                                                                    \
  CustCpuKernelUtils::CustLogInfo(workspace_info, "[%s:%d][%s:%d]:" fmt, __FILE__, __LINE__, __FUNCTION__, __LINE__, \
                                  ##__VA_ARGS__)
#define CUST_AICPU_LOGW(workspace_info, fmt, ...)                                                             \
  CustCpuKernelUtils::CustLogWarning(workspace_info, "[%s:%d][%s:%d]:" fmt, __FILE__, __LINE__, __FUNCTION__, \
                                     __LINE__, ##__VA_ARGS__)
#define CUST_AICPU_LOGE(workspace_info, fmt, ...)                                                                     \
  CustCpuKernelUtils::CustLogError(workspace_info, "[%s:%d][%s:%d]:" fmt, __FILE__, __LINE__, __FUNCTION__, __LINE__, \
                                   ##__VA_ARGS__)

#define CUST_AICPU_CHK_STATUS_RET(workspace_info, expr...) \
  do {                                                     \
    const uint32_t status = (expr);                        \
    if (status != kAicpuKernelStateSucess) {               \
      return status;                                       \
    }                                                      \
  } while (0);

#define CUST_AICPU_CHECK_NULLPTR_VOID(workspace_info, value, logText...) \
  if (value == nullptr) {                                                \
    CUST_AICPU_LOGE(workspace_info, logText);                            \
    return;                                                              \
  }

#define CUST_AICPU_CHECK_FALSE(workspace_info, condition, errorCode, logText...) \
  if (!(condition)) {                                                            \
    CUST_AICPU_LOGE(workspace_info, logText);                                    \
    return errorCode;                                                            \
  }

#define CUST_AICPU_CHECK_NULLPTR(workspace_info, value, errorCode, logText...) \
  if (value == nullptr) {                                                      \
    CUST_AICPU_LOGE(workspace_info, logText);                                  \
    return errorCode;                                                          \
  }

#define CUST_KERNEL_LOG_DEBUG(workspace_info, fmt, ...) CUST_AICPU_LOGD(workspace_info, fmt, ##__VA_ARGS__)
#define CUST_KERNEL_LOG_INFO(workspace_info, fmt, ...) CUST_AICPU_LOGI(workspace_info, fmt, ##__VA_ARGS__)
#define CUST_KERNEL_LOG_WARN(workspace_info, fmt, ...) CUST_AICPU_LOGW(workspace_info, fmt, ##__VA_ARGS__)
#define CUST_KERNEL_LOG_ERROR(workspace_info, fmt, ...) CUST_AICPU_LOGE(workspace_info, fmt, ##__VA_ARGS__)

#define CUST_KERNEL_CHECK_NULLPTR_VOID(workspace_info, value, logText...) \
  if (value == nullptr) {                                                 \
    CUST_AICPU_LOGE(workspace_info, logText);                             \
    return;                                                               \
  }

#define CUST_KERNEL_CHECK_FALSE(workspace_info, condition, errorCode, logText...) \
  if (!(condition)) {                                                             \
    CUST_AICPU_LOGE(workspace_info, logText);                                     \
    return errorCode;                                                             \
  }

#define CUST_KERNEL_CHECK_NULLPTR(workspace_info, value, errorCode, logText...) \
  if (value == nullptr) {                                                       \
    CUST_AICPU_LOGE(workspace_info, logText);                                   \
    return errorCode;                                                           \
  }

#define CUST_KERNEL_CHECK_ASSIGN_64S_MULTI(workspace_info, A, B, result, errorCode)              \
  do {                                                                                           \
    if ((A) != 0 && (B) != 0 && ((INT64_MAX) / (A)) <= (B)) {                                    \
      CUST_AICPU_LOGE(workspace_info, "Integer reversed multiA: %llu * multiB: %llu", (A), (B)); \
      return errorCode;                                                                          \
    }                                                                                            \
    (result) = ((A) * (B));                                                                      \
  } while (0)

#define CUST_KERNEL_CHECK_FALSE_VOID(workspace_info, condition, logText...) \
  if (!(condition)) {                                                       \
    CUST_AICPU_LOGE(workspace_info, logText);                               \
    return;                                                                 \
  }

#define CUST_KERNEL_HANDLE_ERROR(workspace_info, expression, logText...) \
  ;                                                                      \
  do {                                                                   \
    uint32_t ret = expression;                                           \
    if (ret != static_cast<uint32_t>(KERNEL_STATUS_OK)) {                \
      CUST_AICPU_LOGE(workspace_info, logText);                          \
      return ret;                                                        \
    }                                                                    \
  } while (0)

namespace aicpu {
struct WorkspaceInfo {
  void *workspace_addr;
  size_t workspace_size;
};

class CustCpuKernelUtils {
 public:
  static void CustLogDebug(const WorkspaceInfo &workspace_info, const char *fmt, ...);
  static void CustLogWarning(const WorkspaceInfo &workspace_info, const char *fmt, ...);
  static void CustLogInfo(const WorkspaceInfo &workspace_info, const char *fmt, ...);
  static void CustLogError(const WorkspaceInfo &workspace_info, const char *fmt, ...);

 private:
  static void WriteCustLog(const WorkspaceInfo, uint32_t level, const char *fmt, va_list v);
  static void SafeWrite(const WorkspaceInfo, char *msg, size_t len);
};
}  // namespace aicpu
#endif