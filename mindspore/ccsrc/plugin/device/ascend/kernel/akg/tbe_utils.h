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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_AKG_TBE_UTILS_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_AKG_TBE_UTILS_H_
#include <string>
#include <set>
#include <memory>
#include <vector>
#include <utility>
#include <map>
#include <tuple>
#include <unordered_map>
#include <nlohmann/json.hpp>

#include "include/backend/kernel_graph.h"
#include "ir/anf.h"
#include "kernel/kernel.h"
#include "kernel/kash/kernel_pack.h"

namespace mindspore {
namespace kernel {
namespace tbe {
using std::string;
using std::vector;

class TbeUtils {
 public:
  TbeUtils() = default;

  ~TbeUtils() = default;

  static KernelPackPtr SearchCache(const std::string &kernel_name, const bool is_akg = false);

  static KernelPackPtr InsertCache(const std::string &kernel_name, const std::string &processor,
                                   const bool is_akg = false);
};

struct KernelMetaInfo {
  uintptr_t result_;
  uint32_t block_dim_;
  void *handle_;
};
using KernelMetaPtr = std::shared_ptr<KernelMetaInfo>;

class KernelManager {
 public:
  static uintptr_t GenFuncStub(const KernelPack &kernel_pack, bool force_reload, uint32_t *block_dim, void **handle);

 private:
  KernelManager() = default;
  ~KernelManager() = default;
  static int BinaryRegister(const FlexArray &kernel_buffer, void **module, const string &magic,
                            const std::string &func_name, bool has_kernel_list);
  static std::unordered_map<string, KernelMetaPtr> info_table_;
  static std::atomic<uintptr_t> kernel_stub_gen_;
  static std::mutex info_table_mutex_;
};

class KernelMeta {
 public:
  static KernelMeta *GetInstance();
  KernelPackPtr GetKernelPack(const std::string &kernel_name, const bool is_akg = false);

 private:
  KernelMeta() = default;
  ~KernelMeta() = default;
  std::unordered_map<std::string, KernelPackPtr> kernel_pack_map_{};
};
}  // namespace tbe
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_AKG_TBE_UTILS_H_
