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

#include "transform/acl_ir/op_api_lib.h"
#include <dlfcn.h>
#include <map>
#include <vector>
#include <functional>
#include <string>
#include <utility>
#include <unordered_map>
#include <fstream>
#include <regex>
#include "acl/acl_base.h"
#include "acl/acl.h"
#include "transform/symbol/symbol_utils.h"

namespace mindspore::transform {
namespace {
std::string GetOpApiLibName() { return "/lib64/libopapi.so"; }
std::string GetCustOpApiLibName() { return "/op_api/lib/libcust_opapi.so"; }

std::vector<std::string> ParseCustomPriority(std::string file_name) {
  std::ifstream file(file_name);
  std::string line;
  std::vector<std::string> vendor_names;
  if (!file.is_open()) {
    MS_LOG(INFO) << "Could not open the file " << file_name;
    return vendor_names;
  }

  while (std::getline(file, line)) {
    if (line.empty() || line[0] == ';' || line[0] == '#') {
      continue;
    }
    auto pos = line.find('=');
    if (pos == std::string::npos) {
      MS_LOG(ERROR) << "Can not parse file: " << file_name;
      break;
    }
    pos = pos + 1;
    while (pos < line.size()) {
      auto new_pos = line.find(',', pos);
      if (new_pos == std::string::npos) {
        (void)vendor_names.emplace_back(line.substr(pos));
        break;
      }
      (void)vendor_names.emplace_back(line.substr(pos, new_pos - pos));
      pos = new_pos + 1;
    }
    break;
  }
  return vendor_names;
}

void GetAscendDefaultCustomPath(std::vector<std::string> *cust_paths) {
  MS_EXCEPTION_IF_NULL(cust_paths);
  auto ascend_path = mindspore::transform::GetAscendPath();
  std::string custom_path = ascend_path + "opp/vendors/";
  DIR *dir = opendir(custom_path.c_str());
  if (dir == nullptr) {
    MS_LOG(INFO) << "There is no custom path [" << custom_path << "] in ascend path [" << ascend_path << "].";
    return;
  }
  std::string config_file = custom_path + "config.ini";
  auto custom_priority = ParseCustomPriority(config_file);

  for (auto &item_custom : custom_priority) {
    std::string custom_opapi = custom_path + item_custom + GetCustOpApiLibName();
    std::ifstream file(custom_opapi);
    if (!file.good()) {
      MS_LOG(WARNING) << "Checking whether the so exists or if permission to access it is available: " << custom_opapi;
      continue;
    }
    cust_paths->emplace_back(custom_opapi);
    MS_LOG(INFO) << "Add path [" << custom_opapi << " to custom opapi paths.";
  }
  closedir(dir);
}

void *GetOpApiFuncFromLib(void *handler, const char *lib_name, const char *api_name) {
  MS_EXCEPTION_IF_NULL(handler);
  auto func = dlsym(handler, api_name);
  if (func == nullptr) {
    MS_LOG(DEBUG) << "Dlsym " << api_name << " from " << lib_name << " failed!" << dlerror();
  }
  return func;
}

inline void *GetOpApiLibHandler(const std::string &lib_path) {
  auto handler = dlopen(lib_path.c_str(), RTLD_LAZY);
  if (handler == nullptr) {
    MS_LOG(INFO) << "Dlopen " << lib_path << " failed!" << dlerror();
  }
  return handler;
}
}  // namespace

OpApiLib &OpApiLib::GetInstance() {
  static OpApiLib instance;
  return instance;
}

void OpApiLib::LoadOpApiLib() {
  auto cust_paths = common::GetEnv("ASCEND_CUSTOM_OPP_PATH");
  std::vector<std::string> cust_path_vec;
  if (!cust_paths.empty()) {
    MS_LOG(DEBUG) << "ASCEND_CUSTOM_OPP_PATH: " << cust_paths;
    std::regex re{":"};
    std::vector<std::string> split_path_vec(std::sregex_token_iterator(cust_paths.begin(), cust_paths.end(), re, -1),
                                            std::sregex_token_iterator());
    for (const auto &cust_path : split_path_vec) {
      if (cust_path.empty()) {
        continue;
      }
      auto lib_path = cust_path + GetCustOpApiLibName();
      auto ret = access(lib_path.c_str(), F_OK);
      if (ret == 0) {
        cust_path_vec.push_back(lib_path);
      }
    }
  }

  GetAscendDefaultCustomPath(&cust_path_vec);

  for (const auto &cust_lib_path : cust_path_vec) {
    auto cust_handler = GetOpApiLibHandler(cust_lib_path);
    if (cust_handler != nullptr) {
      MS_LOG(DEBUG) << "Load cust open api lib " << cust_lib_path << " success";
      (void)opapi_lib_handle_.emplace_back(std::make_pair(cust_handler, cust_lib_path));
    }
  }

  auto ascend_path = mindspore::transform::GetAscendPath();
  const std::vector<std::string> depend_libs = {"libdummy_tls.so", "libnnopbase.so"};
  for (const auto &dep_lib : depend_libs) {
    (void)GetOpApiLibHandler(ascend_path + "lib64/" + dep_lib);
  }

  auto lib_path = ascend_path + GetOpApiLibName();
  auto handle = GetOpApiLibHandler(lib_path);
  if (handle != nullptr) {
    MS_LOG(DEBUG) << "Load open api lib " << lib_path << " success";
    (void)opapi_lib_handle_.emplace_back(std::make_pair(handle, lib_path));
  }
  MS_LOG(DEBUG) << "Load all open api lib success";
}

void *OpApiLib::GetOpApiFunc(const char *api_name) {
  static std::unordered_map<std::string, void *> opapi_cache;
  auto res = opapi_cache.find(std::string(api_name));
  if (res != opapi_cache.end()) {
    MS_LOG(DEBUG) << "OpApi " << api_name << " hit cache.";
    return res->second;
  }
  if (opapi_lib_handle_.size() == 0) {
    LoadOpApiLib();
  }
  for (const auto &handle : opapi_lib_handle_) {
    const auto api_func = GetOpApiFuncFromLib(handle.first, handle.second.c_str(), api_name);
    if (api_func != nullptr) {
      (void)opapi_cache.emplace(std::string(api_name), api_func);
      MS_LOG(DEBUG) << "Get OpApiFunc [" << api_name << "] from " << handle.second;
      return api_func;
    }
  }
  MS_LOG(WARNING) << "Dlsym " << api_name << " failed!";
  (void)opapi_cache.emplace(std::string(api_name), nullptr);
  return nullptr;
}

std::string OpApiLib::OpApiLibPath() {
  std::string result;
  bool is_first = true;
  for (const auto &item : opapi_lib_handle_) {
    if (is_first) {
      result += item.second;
      is_first = false;
    } else {
      result += "," + item.second;
    }
  }
  return result;
}

}  // namespace mindspore::transform
