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

#include "ms_extension/visible.h"
#include "mindspore/ccsrc/runtime/hardware/device_context_manager.h"

using PluginLoader = mindspore::plugin_loader::PluginLoader;

void load_extension_ascend() {
  std::string plugin_path;
  auto ret = PluginLoader::GetPluginPath(&plugin_path);
  if (!ret) {
    return;
  }
  auto ext_atb_so_path = plugin_path + "/ascend/libmindspore_extension_ascend_atb.so";
  std::stringstream dlopen_error_msg;
  std::map<std::string, void *> plugin_maps;
  (void)PluginLoader::LoadDynamicLib(ext_atb_so_path, &plugin_maps, &dlopen_error_msg);
}

extern "C" EXTENSION_EXPORT void mindspore_extension_init() {
  // load ascend extension by default
  load_extension_ascend();
}
