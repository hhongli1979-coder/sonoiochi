/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_INCLUDE_COMMON_UTILS_LOADLIB_UTILS_H_
#define MINDSPORE_CCSRC_INCLUDE_COMMON_UTILS_LOADLIB_UTILS_H_

#include <string>
#include "include/common/visible.h"
#ifndef _WIN32
#include <dlfcn.h>
#else
#include <windows.h>
#undef ERROR
#undef SM_DEBUG
#endif

namespace mindspore {
class COMMON_EXPORT LoadLibUtils {
 public:
  explicit LoadLibUtils(const std::string &lib_name) : lib_name_(lib_name) {}

  LoadLibUtils() {}
  ~LoadLibUtils();

  void SetLibName(const std::string &name) { lib_name_ = name; }

  bool LoadLib();

  bool HasLoad() { return lib_handle_ != nullptr ? true : false; }

  bool UnLoadLib();

  void *GetFuncHandle(const std::string &func_name);

#ifndef _WIN32
  void SetLoadMode(int mode) { this->mode_ = mode; }
#endif

 private:
  std::string lib_name_;
#ifdef _WIN32
  HMODULE lib_handle_{nullptr};
#else
  void *lib_handle_{nullptr};
  int mode_{RTLD_LAZY};
#endif
};
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_INCLUDE_COMMON_UTILS_LOADLIB_UTILS_H_
