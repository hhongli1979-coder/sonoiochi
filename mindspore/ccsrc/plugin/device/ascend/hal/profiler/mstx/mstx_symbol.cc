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

#include "plugin/device/ascend/hal/profiler/mstx/mstx_symbol.h"

namespace mindspore {
namespace profiler {
namespace ascend {
mstxMarkAFunObj mstxMarkA_ = nullptr;
mstxRangeStartAFunObj mstxRangeStartA_ = nullptr;
mstxRangeEndFunObj mstxRangeEnd_ = nullptr;
mstxDomainCreateAFunObj mstxDomainCreateA_ = nullptr;
mstxDomainDestroyFunObj mstxDomainDestroy_ = nullptr;
mstxDomainMarkAFunObj mstxDomainMarkA_ = nullptr;
mstxDomainRangeStartAFunObj mstxDomainRangeStartA_ = nullptr;
mstxDomainRangeEndFunObj mstxDomainRangeEnd_ = nullptr;

void LoadMstxApiSymbol(const std::string &ascend_path) {
  std::string mstx_plugin_path = ascend_path + "lib64/libms_tools_ext.so";
  char realPath[PATH_MAX] = {0};
  if (realpath(mstx_plugin_path.c_str(), realPath) == nullptr) {
    MS_LOG(WARNING) << "Current cann does not support mstx!";
    return;
  }
  auto handler = mindspore::device::ascend::GetLibHandler(mstx_plugin_path);
  if (handler == nullptr) {
    MS_LOG(WARNING) << "Dlopen libms_tools_ext.so failed! Ignore this log if you don't use mstx.";
    return;
  }
  mstxMarkA_ = DlsymAscendFuncObj(mstxMarkA, handler);
  mstxRangeStartA_ = DlsymAscendFuncObj(mstxRangeStartA, handler);
  mstxRangeEnd_ = DlsymAscendFuncObj(mstxRangeEnd, handler);
  mstxDomainCreateA_ = DlsymAscendFuncObj(mstxDomainCreateA, handler);
  mstxDomainDestroy_ = DlsymAscendFuncObj(mstxDomainDestroy, handler);
  mstxDomainMarkA_ = DlsymAscendFuncObj(mstxDomainMarkA, handler);
  mstxDomainRangeStartA_ = DlsymAscendFuncObj(mstxDomainRangeStartA, handler);
  mstxDomainRangeEnd_ = DlsymAscendFuncObj(mstxDomainRangeEnd, handler);
  MS_LOG(INFO) << "Load mstx api success!";
}

bool IsSupportMstxApi() { return mstxMarkA_ != nullptr; }

bool IsSupportMstxDomainApi() { return mstxDomainCreateA_ != nullptr; }
}  // namespace ascend
}  // namespace profiler
}  // namespace mindspore
