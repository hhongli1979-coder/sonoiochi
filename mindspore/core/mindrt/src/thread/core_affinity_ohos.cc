/**
 * Copyright 2021-2023 Huawei Technologies Co., Ltd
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

#include "thread/core_affinity.h"
#include <string.h>
#include <cstdlib>
#include <string>
#include <algorithm>
#ifdef MS_COMPILE_IOS
#include <sys/types.h>
#include <sys/sysctl.h>
#include <mach/machine.h>
#endif  // MS_COMPILE_IOS
#include "thread/threadpool.h"

namespace mindspore {
std::vector<int> CoreAffinity::GetCoreId(size_t thread_num, BindMode bind_mode) const {
  std::vector<int> bind_id;
  return bind_id;
}

#if defined(__linux__)
int CoreAffinity::SetAffinity(const pthread_t &thread_id, cpu_set_t *cpu_set) { return THREAD_OK; }
#endif  // __linux__

int CoreAffinity::FreeScheduleThreads(const std::vector<Worker *> &workers) { return THREAD_OK; }

int CoreAffinity::BindThreadsToCoreList(const std::vector<Worker *> &workers) { return THREAD_OK; }

int CoreAffinity::BindProcess(BindMode bind_mode) { return THREAD_OK; }
}  // namespace mindspore
