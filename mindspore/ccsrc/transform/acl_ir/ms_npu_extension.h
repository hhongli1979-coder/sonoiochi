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

#ifndef MINDSPORE_CCSRC_TRANSFORM_ACL_IR_MS_NPU_EXTENSION_H_
#define MINDSPORE_CCSRC_TRANSFORM_ACL_IR_MS_NPU_EXTENSION_H_
#include <acl/acl.h>
#include <vector>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include "transform/acl_ir/convert_utils.h"
#include "custom/tensor.h"
#include "custom/visible.h"

namespace mindspore::transform::custom {
using TensorPtr = std::shared_ptr<ms::Tensor>;
using Tensor = ms::Tensor;

struct BACKEND_API MemBlock {
  explicit MemBlock(size_t size);
  ~MemBlock();
  void *ptr_;
};

class BACKEND_API CustomUtils {
 public:
  static void *GetCurrentStream();
  static bool IsSimulation();
  static aclTensor *ConvertTensorImpl(const Tensor &api_tensor);
  static void PrintErrorMessage(const std::string &);
  static void GetCrossStreamAddressImpl(std::vector<std::pair<uint32_t, void *>> *cross_stream_addresses,
                                        const Tensor &api_tensor);
  static void ProcessCrossStreamAddress(const std::string &op_name,
                                        std::vector<std::pair<uint32_t, void *>> cross_stream_address);
  static void PostProcessForCustom(const std::string &op_name,
                                   std::vector<std::pair<uint32_t, void *>> cross_stream_address);
};

template <typename T>
static void GetCrossStreamAddressInfo(std::vector<std::pair<uint32_t, void *>> *cross_stream_addresses,
                                      const T &input) {
  if constexpr (std::is_same_v<T, Tensor>) {
    CustomUtils::GetCrossStreamAddressImpl(cross_stream_addresses, input);
  }
}

template <typename... T>
static std::vector<std::pair<uint32_t, void *>> GetCrossStreamAddress(const T &... args) {
  // memory_stream_addresses pair : memory_stream_id, address.
  std::vector<std::pair<uint32_t, void *>> cross_stream_addresses;
  (GetCrossStreamAddressInfo(&cross_stream_addresses, args), ...);
  return cross_stream_addresses;
}

inline aclTensor *ConvertType(const Tensor &tensor) { return CustomUtils::ConvertTensorImpl(tensor); }

template <typename T, typename = std::enable_if_t<std::is_scalar_v<T>>>
T ConvertType(T value) {
  return value;
}

template <typename... Ts>
constexpr auto ConvertTypes(const Ts &... args) {
  return std::make_tuple(ConvertType(args)...);
}

#define CUSTOM_LAUNCH_CMD(aclnn_api, ...)                                                                              \
  do {                                                                                                                 \
    static auto simu = mindspore::transform::custom::CustomUtils::IsSimulation();                                      \
    if (simu) {                                                                                                        \
      break;                                                                                                           \
    }                                                                                                                  \
    static const auto initMemAddr = mindspore::transform::GetOpApiFunc("InitHugeMemThreadLocal");                      \
    static const auto getWorkspaceSizeFuncAddr = mindspore::transform::GetOpApiFunc(#aclnn_api "GetWorkspaceSize");    \
    static const auto opApiFuncAddr = mindspore::transform::GetOpApiFunc(#aclnn_api);                                  \
    static const auto unInitMemAddr = mindspore::transform::GetOpApiFunc("UnInitHugeMemThreadLocal");                  \
    static const auto releaseMemAddr = mindspore::transform::GetOpApiFunc("ReleaseHugeMem");                           \
    auto api_name = std::string(#aclnn_api);                                                                           \
    if (getWorkspaceSizeFuncAddr == nullptr) {                                                                         \
      mindspore::transform::custom::CustomUtils::PrintErrorMessage(api_name +                                          \
                                                                   "GetWorkspaceSize can not be find, please check!"); \
    }                                                                                                                  \
    if (opApiFuncAddr == nullptr) {                                                                                    \
      mindspore::transform::custom::CustomUtils::PrintErrorMessage(api_name + " can not be find, please check!");      \
    }                                                                                                                  \
    auto init_mem_func = reinterpret_cast<int (*)(void *, bool)>(initMemAddr);                                         \
    if (init_mem_func) {                                                                                               \
      init_mem_func(nullptr, false);                                                                                   \
    }                                                                                                                  \
    uint64_t workspace_size = 0;                                                                                       \
    mindspore::transform::aclOpExecutor *executor = nullptr;                                                           \
    uint64_t *workspace_size_addr = &workspace_size;                                                                   \
    mindspore::transform::aclOpExecutor **executor_addr = &executor;                                                   \
    auto converted_params =                                                                                            \
      mindspore::transform::custom::ConvertTypes(__VA_ARGS__, workspace_size_addr, executor_addr);                     \
    static auto get_workspace_size_func =                                                                              \
      mindspore::transform::ConvertToOpApiFunc(converted_params, getWorkspaceSizeFuncAddr);                            \
    auto workspace_status = mindspore::transform::call(get_workspace_size_func, converted_params);                     \
    if (workspace_status != 0) {                                                                                       \
      mindspore::transform::custom::CustomUtils::PrintErrorMessage("GetWorkspace call failed, please check!");         \
    }                                                                                                                  \
    void *workspace_addr = nullptr;                                                                                    \
    if (workspace_size != 0) {                                                                                         \
      auto work_ptr = std::make_shared<mindspore::transform::custom::MemBlock>(workspace_size);                        \
      workspace_addr = work_ptr->ptr_;                                                                                 \
    }                                                                                                                  \
    auto run_api_func =                                                                                                \
      reinterpret_cast<int (*)(void *, uint64_t, mindspore::transform::aclOpExecutor *, const aclrtStream)>(           \
        opApiFuncAddr);                                                                                                \
    auto acl_stream = mindspore::transform::custom::CustomUtils::GetCurrentStream();                                   \
    auto api_ret = run_api_func(workspace_addr, workspace_size, executor, acl_stream);                                 \
    if (api_ret != 0) {                                                                                                \
      mindspore::transform::custom::CustomUtils::PrintErrorMessage("Call " + api_name +                                \
                                                                   " failed, detail:" + aclGetRecentErrMsg());         \
    }                                                                                                                  \
    static const auto releaseMemFunc = reinterpret_cast<void (*)(void *, bool)>(releaseMemAddr);                       \
    if (releaseMemFunc) {                                                                                              \
      releaseMemFunc(nullptr, false);                                                                                  \
    }                                                                                                                  \
    static const auto unInitMemFunc = reinterpret_cast<void (*)(void *, bool)>(unInitMemAddr);                         \
    if (unInitMemFunc) {                                                                                               \
      unInitMemFunc(nullptr, false);                                                                                   \
    }                                                                                                                  \
    auto cross_stream_address = mindspore::transform::custom::GetCrossStreamAddress(__VA_ARGS__);                      \
    mindspore::transform::custom::CustomUtils::PostProcessForCustom(api_name, cross_stream_address);                   \
  } while (false)

}  // namespace mindspore::transform::custom

#endif  // MINDSPORE_CCSRC_TRANSFORM_ACL_IR_MS_NPU_EXTENSION_H_
