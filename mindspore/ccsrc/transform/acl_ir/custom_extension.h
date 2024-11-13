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

#ifndef MINDSPORE_CCSRC_KERNEL_CUSTOM_EXTENSION_H_
#define MINDSPORE_CCSRC_KERNEL_CUSTOM_EXTENSION_H_
#include <vector>
#include <iostream>
#include <memory>
#include "mindapi/base/macros.h"
#include "transform/acl_ir/convert_utils.h"
#include "custom/tensor.h"
namespace mindspore::transform::custom {
using TensorPtr = std::shared_ptr<mindspore::custom::Tensor>;

struct BACKEND_API MemBlock {
  explicit MemBlock(size_t size);
  ~MemBlock();
  void *ptr_;
};

class BACKEND_API CustomUtils {
 public:
  static void *GetCurrentStream();
  static void *AllocateMemory(size_t size);
  static void FreeMemory(void *ptr);
  static aclTensor *ConvertTensorImpl(const TensorPtr &tensor);
  static void CheckCustom(bool result, std::string msg);
};

inline aclTensor *ConvertType(const TensorPtr &tensor) { return CustomUtils::ConvertTensorImpl(tensor); }

template <typename T, typename = std::enable_if_t<std::is_scalar_v<T>>>
T ConvertType(T value) {
  return value;
}

template <typename... Ts>
constexpr auto ConvertTypes(const Ts &... args) {
  return std::make_tuple(ConvertType(args)...);
}

#define CUSTOM_LAUNCH_ACLNN(aclnn_api, ...)                                                                           \
  do {                                                                                                                \
    static const auto initMemAddr = transform::GetOpApiFunc("InitHugeMemThreadLocal");                                \
    static const auto getWorkspaceSizeFuncAddr = transform::GetOpApiFunc(#aclnn_api "GetWorkspaceSize");              \
    static const auto opApiFuncAddr = transform::GetOpApiFunc(#aclnn_api);                                            \
    static const auto unInitMemAddr = transform::GetOpApiFunc("UnInitHugeMemThreadLocal");                            \
    static const auto releaseMemAddr = transform::GetOpApiFunc("ReleaseHugeMem");                                     \
    CheckCustom(getWorkspaceSizeFuncAddr == nullptr, #aclnn_api + "GetWorkspaceSize can not be find, please check!"); \
    CheckCustom(opApiFuncAddr == nullptr, #aclnn_api + " can not be find, please check!");                            \
    auto init_mem_func = reinterpret_cast<int (*)(void *, bool)>(initMemAddr);                                        \
    if (init_mem_func) {                                                                                              \
      init_mem_func(nullptr, false);                                                                                  \
    }                                                                                                                 \
    uint64_t workspace_size = 0;                                                                                      \
    transform::aclOpExecutor *executor = nullptr;                                                                     \
    uint64_t *workspace_size_addr = &workspace_size;                                                                  \
    transform::aclOpExecutor **executor_addr = &executor;                                                             \
    auto converted_params = transform::custom::ConvertTypes(__VA_ARGS__, workspace_size_addr, executor_addr);         \
    static auto get_workspace_size_func = transform::ConvertToOpApiFunc(converted_params, getWorkspaceSizeFuncAddr);  \
    auto workspace_status = transform::call(get_workspace_size_func, converted_params);                               \
    CheckCustom(workspace_status != 0, "GetWorkspace call failed, please check!");                                    \
    void *workspace_addr = nullptr;                                                                                   \
    if (workspace_size != 0) {                                                                                        \
      auto work_ptr = std::make_shared<transform::custom::MemBlock>(workspace_size);                                  \
      workspace_addr = work_ptr->ptr_;                                                                                \
    }                                                                                                                 \
    auto run_api_func =                                                                                               \
      reinterpret_cast<int (*)(void *, uint64_t, transform::aclOpExecutor *, const aclrtStream)>(opApiFuncAddr);      \
    auto acl_stream = transform::custom::CustomUtils::GetCurrentStream();                                             \
    auto api_ret = run_api_func(workspace_addr, workspace_size, executor, acl_stream);                                \
    CheckCustom(api_ret != 0, "Call " + #aclnn_api + " failed, detail:" + aclGetRecentErrMsg());                      \
    auto releaseMemFunc = reinterpret_cast<void (*)(void *, bool)>(releaseMemAddr);                                   \
    if (releaseMemFunc) {                                                                                             \
      releaseMemFunc(nullptr, false);                                                                                 \
    }                                                                                                                 \
    auto unInitMemFunc = reinterpret_cast<void (*)(void *, bool)>(unInitMemAddr);                                     \
    if (unInitMemFunc) {                                                                                              \
      unInitMemFunc(nullptr, false);                                                                                  \
    }                                                                                                                 \
  } while (false)

}  // namespace mindspore::transform::custom

#endif  // MINDSPORE_CCSRC_KERNEL_CUSTOM_EXTENSION_H_
