/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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
#ifdef __ANDROID__
#include <asm/hwcap.h>
#include "common_c/utils.h"
#include <sys/auxv.h>
#endif

#ifdef __APPLE__
#include <TargetConditionals.h>
#if TARGET_OS_IPHONE
#include <sys/sysctl.h>
#include <mach/machine.h>
#define __IOS__ 1
#else
#endif
#endif
#include "common_c/mslog.h"
#include "csrc/inner_context.h"

namespace mindspore {
namespace predict_c {
InnerContext::InnerContext() : Context() {}

#if defined(MS_USE_FP16) && __IOS__
static cpu_type_t getHWCPUType() {
  cpu_type_t value = 0;
  size_t len = sizeof(value);
  sysctlbyname("hw.cputype", &value, &len, NULL, 0);
  return value;
}

static cpu_subtype_t getHWCPUSubtype() {
  cpu_subtype_t value = 0;
  size_t len = sizeof(value);
  sysctlbyname("hw.cpusubtype", &value, &len, NULL, 0);
  return value;
}
#endif  //__IOS__

InnerContext::InnerContext(const Context &ctx) : Context(ctx.threadNum, ctx.allocator, ctx.deviceCtx) {
  { /* check armv8.2 */
#ifdef __ANDROID__
    int hwcap_type = 16;
    uint32_t hwcap = getauxval(hwcap_type);
#if defined(__aarch64__)
    if (hwcap & HWCAP_FPHP) {
#elif defined(__arm__)
    if (hwcap & HWCAP_HALF) {
#endif
      MS_LOGI("Hw cap support FP16, hwcap: 0x%x", hwcap);
      support_optimize_ops = true;
#if defined(__aarch64__)
    }
#elif defined(__arm__)
    }
#endif
#endif  //__ANDROID__
  }

#if defined(MS_USE_FP16) && (defined(__arm__) || defined(__aarch64__))

#ifdef __ANDROID__
  int hwcap_type = 16;
  uint32_t hwcap = getHwCap(hwcap_type);
#if defined(__aarch64__)
  if (hwcap & HWCAP_FPHP) {
#elif defined(__arm__)
  if (hwcap & HWCAP_HALF) {
#endif
    MS_LOGI("Hw cap support FP16, hwcap: 0x%x", hwcap);
    supportFP16 = true;
#if defined(__aarch64__)
  }
#elif defined(__arm__)
  }
#endif
#endif  //__ANDROID__

#if __IOS__
  cpu_type_t hwCPUType = getHWCPUType();
  cpu_subtype_t hwCPUSubType = getHWCPUSubtype();
#if defined(__aarch64__)
  if (hwCPUType == CPU_TYPE_ARM64) {
#elif defined(__arm__)
  if (hwCPUType == CPU_TYPE_ARM && hwCPUSubType > CPU_SUBTYPE_ARM_V8) {
#endif
    MS_LOGI("Hw cap support FP16 on ios");
    supportFP16 = true;
#if defined(__aarch64__)
  }
#elif defined(__arm__)
  }
#endif
#endif  // __IOS__
#endif  // MS_USE_FP16
}
}  // namespace predict_c
}  // namespace mindspore
