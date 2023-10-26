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