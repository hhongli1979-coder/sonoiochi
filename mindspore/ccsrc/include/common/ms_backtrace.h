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
#ifndef MINDSPORE_CCSRC_INCLUDE_COMMON_MS_BACKTRACE_H_
#define MINDSPORE_CCSRC_INCLUDE_COMMON_MS_BACKTRACE_H_

#include <execinfo.h>  // backtrace, backtrace_symbols
#include <unistd.h>    // readlink
#include <cstdio>      // fopen, fprintf, fclose
#include <cstdlib>     // free, getenv
#include <cstring>     // strlen, strcpy
#include <string>
#include <map>
#include <vector>
#include <cxxabi.h>
#include "utils/ms_utils.h"
#include "utils/hash_map.h"
#include "utils/log_adapter.h"
#include "utils/convert_utils_base.h"
#include "include/common/visible.h"
#include "mindrt/include/async/spinlock.h"

namespace mindspore {
namespace boost {
class COMMON_EXPORT BackTrace {
 public:
  static std::pair<char **, int> GetStack(size_t num = 20);
  static std::string FiltAndDecode(const std::pair<char **, int> &callstack);
  static std::string GetParsedStack(size_t num = 20);
};
}  // namespace boost
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_INCLUDE_COMMON_MS_BACKTRACE_H_
