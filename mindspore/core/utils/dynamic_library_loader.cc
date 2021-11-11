/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "mindspore/core/utils/dynamic_library_loader.h"
#include <climits>
#ifndef _WIN32
#include <dlfcn.h>
#else
#include <windows.h>
#endif
#include "mindspore/core/utils/log_adapter.h"
#include "utils/file_utils.h"

namespace mindspore {
int DynamicLibraryLoader::Open(const std::string &lib_path) {
  if (handler_ != nullptr) {
    return -1;
  }
  auto real_path = FileUtils::GetRealPath(lib_path.c_str());
  if (!real_path.has_value()) {
    MS_LOG(ERROR) << "Real path of " + lib_path + " is invalid.";
    return -1;
  }

#ifndef _WIN32
#ifndef ENABLE_ARM
  handler_ = dlopen(real_path.value().c_str(), RTLD_LAZY | RTLD_DEEPBIND);
#else
  handler_ = dlopen(real_path.value().c_str(), RTLD_LAZY);
#endif
#else
  handler_ = LoadLibrary(real_path.value().c_str());
#endif
  if (handler_ == nullptr) {
    MS_LOG(ERROR) << "handler is nullptr.";
    return -1;
  }
  return 0;
}

void *DynamicLibraryLoader::GetFunc(const std::string &func_name) {
#ifndef _WIN32
  return dlsym(handler_, func_name.c_str());
#else
  auto func = GetProcAddress(reinterpret_cast<HINSTANCE__ *>(handler_), func_name.c_str());
  return reinterpret_cast<void *>(func);
#endif
}

int DynamicLibraryLoader::Close() {
  if (handler_ == nullptr) {
    return 0;
  }
#ifndef _WIN32
  auto close_res = dlclose(handler_);
  if (close_res != 0) {
    MS_LOG(ERROR) << "can not close handler";
    return -1;
  }
#else
  auto close_res = FreeLibrary(reinterpret_cast<HINSTANCE__ *>(handler_));
  if (close_res == 0) {
    MS_LOG(ERROR) << "can not close handler";
    return -1;
  }
#endif
  handler_ = nullptr;
  return 0;
}

DynamicLibraryLoader::~DynamicLibraryLoader() {
  if (handler_ != nullptr) {
    Close();
  }
}
}  // namespace mindspore
