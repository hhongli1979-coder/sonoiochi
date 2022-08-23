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
#include "include/common/utils/loadlib_utils.h"
#include "utils/log_adapter.h"
namespace mindspore {
LoadLibUtils::~LoadLibUtils() {
  if (lib_handle_ != nullptr) {
    (void)this->UnLoadLib();
  }
}

bool LoadLibUtils::LoadLib() {
  if (lib_handle_ != nullptr) {
    MS_LOG(INFO) << "had Load " + lib_name_ + " success, not need to load again.";
    return true;
  }
#ifdef _WIN32
  lib_handle_ = LoadLibrary(lib_name_.c_str());
#else
  lib_handle_ = dlopen(lib_name_.c_str(), mode_);
#endif
  if (lib_handle_ == nullptr) {
    MS_LOG(ERROR) << "Load " + lib_name_ + " failed.";
    return false;
  }
  return true;
}

void *LoadLibUtils::GetFuncHandle(const std::string &func_name) {
  if (lib_handle_ == nullptr) {
    MS_LOG(ERROR) << "lib not load.";
    return nullptr;
  }
#ifdef _WIN32
  void *symbol = reinterpret_cast<void *>(GetProcAddress(lib_handle_, func_name.c_str()));
#else
  void *symbol = dlsym(lib_handle_, func_name.c_str());
#endif
  if (symbol == nullptr) {
    MS_LOG(ERROR) << "Dynamically load symbol " << func_name << " failed.";
  }
  return symbol;
}

bool LoadLibUtils::UnLoadLib() {
  if (lib_handle_ == nullptr) {
    MS_LOG(ERROR) << "UnLoad " + lib_name_ + " failed. Because Not Load it now";
    return false;
  }
#ifdef _WIN32
  if (!FreeLibrary(lib_handle_)) {
    MS_LOG(ERROR) << "UnLoad " + lib_name_ + " failed.";
    return false;
  }
#else
  if (dlclose(lib_handle_) != 0) {
    MS_LOG(ERROR) << "UnLoad " + lib_name_ + " failed.";
    return false;
  }
#endif
  lib_handle_ = nullptr;
  return true;
}
}  // namespace mindspore
