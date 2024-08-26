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

#include "include/common/ms_backtrace.h"
namespace mindspore {
namespace boost {
static std::unordered_map<void *, std::string> unfree_stack;
constexpr size_t MAX_SIZE = 100;
namespace {
// 获取函数名
std::string GetFunctionName(const char *symbol) {
  size_t len = strlen(symbol);
  const char *start = symbol;
  const char *end = symbol;

  // 寻找第一个 '(' 和最后一个 ')'
  while (*start != '(' && start < symbol + len) ++start;

  while (end < symbol + len && *end != ')') ++end;
  while (end >= symbol && *end != '+') --end;

  // 检查是否有有效的函数名
  if (start == symbol + len || end == symbol + len) return "";

  // 复制函数名
  return std::string(start + 1, end - start - 1);
}

std::string DecodeCFilt(const std::string &functionName) {
  int status = -4;  // Some arbitrary value to eliminate the compiler warning

  // 分配空间用于存放c后的符号
  std::unique_ptr<char, void (*)(void *)> res{abi::__cxa_demangle(functionName.c_str(), NULL, NULL, &status),
                                              std::free};

  // 检查解码是否成功
  return (status == 0) ? res.get() : functionName;
}
}  // namespace

std::pair<char **, int> BackTrace::GetStack(size_t num) {
  if (num < 0 || num > MAX_SIZE) {
    MS_EXCEPTION(ValueError) << "Num(" << num << ") > MAX_SIZE(" << MAX_SIZE << ").";
  }
  void *callstack[num];
  int frames = backtrace(callstack, num);

  // decode
  char **strs = backtrace_symbols(callstack, frames);
  if (strs == nullptr) {
    MS_EXCEPTION(RuntimeError) << "backtrace_symbols failed";
  }
  int count = 0;
  while (strs[count] != nullptr) {
    ++count;
  }
  return std::make_pair(strs, frames);
}

std::string BackTrace::FiltAndDecode(const std::pair<char **, int> &callstack) {
  auto strs = callstack.first;
  auto frames = callstack.second;
  std::ostringstream buf;
  buf << "\n";
  std::string real_func_name;
  // 遍历堆栈跟踪
  for (int i = 0; i < frames; ++i) {
    std::string func_name = GetFunctionName(strs[i]);
    if (!func_name.empty()) {
      real_func_name = DecodeCFilt(func_name);
    } else {
      continue;
    }
    buf << real_func_name << "\n";
  }
  return buf.str();
}

std::string BackTrace::GetParsedStack(size_t num) { return FiltAndDecode(GetStack(num)); }
}  // namespace boost
}  // namespace mindspore