/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_ASCEND_REMOTE_MEM_ADAPTER_H_
#define MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_ASCEND_REMOTE_MEM_ADAPTER_H_

#include <atomic>
#include <memory>
#include <map>
#include <vector>
#include <set>
#include <string>
#include <fstream>
#include <iostream>

#include "acl/acl.h"
#include "uvm_dom_mng.h"
#include "ops_utils/op_constants.h"
#include "utils/dlopen_macro.h"
#include "utils/log_adapter.h"

#include "include/common/utils/anfalgo.h"
#include "include/backend/mem_reuse/mem_dynamic_allocator.h"
#include "include/common/utils/utils.h"
#include "utils/ms_context.h"
#include "plugin/res_manager/ascend/visible.h"
#include "plugin/res_manager/ascend/symbol_interface/symbol_utils.h"
#include "plugin/res_manager/ascend/symbol_interface/acl_rt_symbol.h"
#include "plugin/res_manager/ascend/symbol_interface/acl_uvm_symbol.h"

namespace mindspore {
namespace device {
namespace ascend {
class AscendRemoteMemAdapter;
using AscendRemoteMemAdapterPtr = std::shared_ptr<AscendRemoteMemAdapter>;

class ASCEND_RES_MANAGER_EXPORT AscendRemoteMemAdapter {
 public:
  static AscendRemoteMemAdapter &GetInstance() {
    static AscendRemoteMemAdapter instance{};
    return instance;
  }

  virtual ~AscendRemoteMemAdapter() = default;

 public:
  size_t GetRoundUpAlignSize(size_t input_size) const;
  size_t GetRoundDownAlignSize(size_t input_size) const;

  void *AllocUnifiedMem(size_t size);
  bool FreeUnifiedMem(const void *addr);

  // Set Uvm by advise.
  bool SetUvmAdvise(const void *addr, size_t size, bool remote);

  void GetUvmQueryInfo(const void *addr, uvm_query_info *info);

  static const bool IsEnabled() {
    static bool is_enable_uvm = IsUnifiedMemEnabled();
    return is_enable_uvm;
  }

  // Release physical memory.
  bool ReleasePhyMem(void *addr, size_t size);

  // Flush physical memory in device.
  void FlushPhyMem(uint32_t device_id, void *addr, size_t size);

 private:
  static const bool IsUnifiedMemEnabled() {
    if (common::GetEnv("MS_DEV_ENABLE_REMOTE_MEMORY") == "1") {
      MS_LOG(INFO) << "unified memory is explicitly enabled.";
      return true;
    }
    MS_LOG(INFO) << "unified memory is disabled default.";
    return false;
  }
};
}  // namespace ascend
}  // namespace device
}  // namespace mindspore

#endif
