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

#ifndef MINDSPORE_CCSRC_DEBUG_PROFILER_MSTX_MSTXIMPL_H_
#define MINDSPORE_CCSRC_DEBUG_PROFILER_MSTX_MSTXIMPL_H_

#include <atomic>
#include "include/common/visible.h"
#include "debug/profiler/mstx/mstx_symbol.h"

namespace mindspore {
namespace profiler {
namespace ascend {
namespace mstx {

class PROFILER_EXPORT MstxEnableController {
public:
  MstxEnableController();
  ~MstxEnableController() = default;

  static MstxEnableController &GetInstance() {
    static MstxEnableController instance;
    return instance;
  }

  void ProfEnable();
  void ProfDisable();
  bool IsEnable();

  bool IsSupportMstxApi(bool withDomain);

private:
  bool IsMsptiEnable();

private:
  std::atomic<bool> isProfEnable_{false};
  bool isMstxSupport_{false};
  bool isMstxDomainSupport_{false};
};

PROFILER_EXPORT void MarkAImpl(mstxDomainHandle_t domain, const char *message, void *stream);
PROFILER_EXPORT uint64_t RangeStartAImpl(mstxDomainHandle_t domain, const char *message, void *stream);
PROFILER_EXPORT void RangeEndImpl(mstxDomainHandle_t domain, uint64_t txTaskId);
PROFILER_EXPORT mstxDomainHandle_t CreateDomainAImpl(const char *domainName);
PROFILER_EXPORT void DestroyDomainAImpl(mstxDomainHandle_t domain);

} // namespace mstx
} // namespace ascend
} // namespace profiler
} // namespace mindspore
#endif  // MINDSPORE_CCSRC_DEBUG_PROFILER_MSTX_MSTXIMPL_H_
