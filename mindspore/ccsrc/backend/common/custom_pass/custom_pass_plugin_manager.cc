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

#include "backend/common/custom_pass/custom_pass_plugin.h"
#include "utils/log_adapter.h"
#include "utils/file_utils.h"
#include <algorithm>

#if !defined(_WIN32) && !defined(_WIN64)
#include <dlfcn.h>
#else
#include <windows.h>
#endif

namespace mindspore {
namespace opt {

bool CustomPassPluginManager::LoadPlugin(const std::string &plugin_path, const std::string &pass_name, const std::string &device) {
  // 检查文件是否存在
  if (!FileUtils::FileExists(plugin_path)) {
    MS_LOG(ERROR) << "Plugin file not found: " << plugin_path;
    return false;
  }

  // 检查文件扩展名
  std::string extension = FileUtils::GetFileExtension(plugin_path);
  if (extension != ".so" && extension != ".dll" && extension != ".dylib") {
    MS_LOG(ERROR) << "Unsupported plugin file extension: " << extension;
    return false;
  }

  // 检查插件是否已经加载
  std::string plugin_name = FileUtils::GetFileName(plugin_path);
  if (plugins_.find(plugin_name) != plugins_.end()) {
    MS_LOG(INFO) << "Plugin " << plugin_name << " already loaded, registering additional pass: " << pass_name;
    // 插件已加载，只记录新的Pass设备映射
    pass_device_map_[pass_name] = device;
    return true;
  }

  // 加载动态库
  void *handle = LoadDynamicLibrary(plugin_path);
  if (!handle) {
    return false;
  }

  // 获取创建函数
  auto create_func = GetCreatePluginFunction(handle, plugin_path);
  if (!create_func) {
    CloseDynamicLibrary(handle);
    return false;
  }

  // 创建插件实例
  auto plugin = std::shared_ptr<CustomPassPlugin>(create_func());
  if (!plugin) {
    MS_LOG(ERROR) << "Failed to create plugin instance from: " << plugin_path;
    CloseDynamicLibrary(handle);
    return false;
  }

  // 初始化插件
  if (!plugin->Initialize()) {
    MS_LOG(ERROR) << "Failed to initialize plugin: " << plugin_path;
    CloseDynamicLibrary(handle);
    return false;
  }

  // 保存插件和句柄
  std::string actual_plugin_name = plugin->GetPluginName();
  if (plugins_.find(actual_plugin_name) != plugins_.end()) {
    MS_LOG(INFO) << "Plugin " << actual_plugin_name << " already loaded, registering additional pass: " << pass_name;
    // 不卸载旧插件，只记录新的Pass设备映射
    pass_device_map_[pass_name] = device;
    return true;
  }

  // 记录Pass设备映射和插件信息
  pass_device_map_[pass_name] = device;
  plugins_[actual_plugin_name] = plugin;
  plugin_handles_[actual_plugin_name] = handle;

  MS_LOG(INFO) << "Successfully loaded plugin: " << actual_plugin_name << " from " << plugin_path << " with pass: " << pass_name;
  return true;
}

void CustomPassPluginManager::UnloadPlugin(const std::string &plugin_name) {
  if (plugins_.find(plugin_name) != plugins_.end()) {
    UnloadPluginInternal(plugin_name);
    MS_LOG(INFO) << "Successfully unloaded plugin: " << plugin_name;
  }
}

void CustomPassPluginManager::UnloadAllPlugins() {
  std::vector<std::string> plugin_names;
  for (const auto &pair : plugins_) {
    plugin_names.push_back(pair.first);
  }

  for (const auto &plugin_name : plugin_names) {
    UnloadPlugin(plugin_name);
  }
  
  // 清理所有映射（以防万一）
  plugins_.clear();
  plugin_handles_.clear();
  pass_device_map_.clear();
}

std::vector<std::shared_ptr<CustomPassPlugin>> CustomPassPluginManager::GetAllPlugins() {
  std::vector<std::shared_ptr<CustomPassPlugin>> result;
  for (const auto &pair : plugins_) {
    result.push_back(pair.second);
  }
  return result;
}

std::shared_ptr<CustomPassPlugin> CustomPassPluginManager::GetPlugin(const std::string &plugin_name) {
  auto iter = plugins_.find(plugin_name);
  if (iter != plugins_.end()) {
    return iter->second;
  }
  return nullptr;
}

void CustomPassPluginManager::RegisterPassesToOptimizer(std::shared_ptr<GraphOptimizer> optimizer, const std::string &device) {
  // 按优先级排序插件
  std::vector<std::pair<std::string, std::shared_ptr<CustomPassPlugin>>> sorted_plugins;
  for (const auto &pair : plugins_) {
    sorted_plugins.emplace_back(pair.first, pair.second);
  }

  std::sort(sorted_plugins.begin(), sorted_plugins.end(),
            [](const auto &a, const auto &b) { return a.second->GetPriority() < b.second->GetPriority(); });

  // 注册pass到优化器
  for (const auto &pair : sorted_plugins) {
    if (!pair.second->IsEnabled()) {
      continue;
    }
    
    auto pass_manager = std::make_shared<PassManager>("custom_" + pair.first);
    pair.second->RegisterPasses(pass_manager);
    
    // 过滤Pass：只添加目标设备匹配的Pass
    auto filtered_pass_manager = std::make_shared<PassManager>("custom_" + pair.first + "_filtered");
    for (const auto &pass : pass_manager->Passes()) {
      const std::string &pass_name = pass->name();
      auto device_iter = pass_device_map_.find(pass_name);
      if (device_iter != pass_device_map_.end()) {
        // 检查Pass是否应该在当前设备上执行
        if (device_iter->second == "all" || device_iter->second == device) {
          filtered_pass_manager->AddPass(pass);
          MS_LOG(INFO) << "Registered pass: " << pass_name << " for device: " << device;
        }
      } else {
        // 如果没有设备映射，默认在所有设备上执行
        filtered_pass_manager->AddPass(pass);
        MS_LOG(INFO) << "Registered pass: " << pass_name << " for all devices (no device mapping)";
      }
    }
    
    if (!filtered_pass_manager->Passes().empty()) {
      optimizer->AddPassManager(filtered_pass_manager);
      MS_LOG(INFO) << "Added pass manager from plugin: " << pair.first << " for device: " << device;
    }
  }
}

bool CustomPassPluginManager::LoadPluginsFromDirectory(const std::string &directory_path, const std::string &device) {
  if (!FileUtils::FileExists(directory_path) || !FileUtils::IsDirectory(directory_path)) {
    MS_LOG(ERROR) << "Directory does not exist or is not a directory: " << directory_path;
    return false;
  }

  bool success = true;
  std::vector<std::string> files = FileUtils::GetDirectoryFiles(directory_path);
  for (const auto &file_path : files) {
    std::string extension = FileUtils::GetFileExtension(file_path);
    if (extension == ".so" || extension == ".dll" || extension == ".dylib") {
      // 对于目录加载，使用文件名作为Pass名称
      std::string pass_name = FileUtils::GetFileName(file_path);
      if (!LoadPlugin(file_path, pass_name, device)) {
        success = false;
      }
    }
  }

  return success;
}

bool CustomPassPluginManager::IsPluginLoaded(const std::string &plugin_name) const {
  return plugins_.find(plugin_name) != plugins_.end();
}

std::vector<std::string> CustomPassPluginManager::GetLoadedPluginNames() const {
  std::vector<std::string> names;
  for (const auto &pair : plugins_) {
    names.push_back(pair.first);
  }
  return names;
}

void CustomPassPluginManager::UnloadPluginInternal(const std::string &plugin_name) {
  auto plugin_iter = plugins_.find(plugin_name);
  auto handle_iter = plugin_handles_.find(plugin_name);

  if (plugin_iter != plugins_.end() && handle_iter != plugin_handles_.end()) {
    // 清理插件
    plugin_iter->second->Cleanup();

    // 卸载动态库
    DestroyPluginInstance(handle_iter->second, plugin_iter->second.get());
    CloseDynamicLibrary(handle_iter->second);

    plugins_.erase(plugin_iter);
    plugin_handles_.erase(handle_iter);
    // 清理该插件的所有Pass设备映射
    for (auto it = pass_device_map_.begin(); it != pass_device_map_.end();) {
      // 这里需要根据插件名称找到对应的Pass，暂时简单清理所有映射
      // 在实际使用中，可能需要更精确的映射关系
      it = pass_device_map_.erase(it);
    }
  }
}

void *CustomPassPluginManager::LoadDynamicLibrary(const std::string &plugin_path) {
#if !defined(_WIN32) && !defined(_WIN64)
  void *handle = dlopen(plugin_path.c_str(), RTLD_LAZY | RTLD_LOCAL);
  if (!handle) {
    MS_LOG(ERROR) << "Failed to load plugin: " << plugin_path << ", error: " << dlerror();
    return nullptr;
  }
#else
  void *handle = LoadLibrary(plugin_path.c_str());
  if (!handle) {
    MS_LOG(ERROR) << "Failed to load plugin: " << plugin_path << ", error: " << GetLastError();
    return nullptr;
  }
#endif
  return handle;
}

CustomPassPluginManager::CreatePluginFunc CustomPassPluginManager::GetCreatePluginFunction(void *handle, const std::string &plugin_path) {
#if !defined(_WIN32) && !defined(_WIN64)
  auto create_func = reinterpret_cast<CreatePluginFunc>(dlsym(handle, "CreatePlugin"));
  if (!create_func) {
    MS_LOG(ERROR) << "Failed to find CreatePlugin function in: " << plugin_path << ", error: " << dlerror();
    return nullptr;
  }
#else
  auto create_func = reinterpret_cast<CreatePluginFunc>(GetProcAddress(static_cast<HMODULE>(handle), "CreatePlugin"));
  if (!create_func) {
    MS_LOG(ERROR) << "Failed to find CreatePlugin function in: " << plugin_path << ", error: " << GetLastError();
    return nullptr;
  }
#endif
  return create_func;
}

void CustomPassPluginManager::DestroyPluginInstance(void *handle, CustomPassPlugin *plugin) {
#if !defined(_WIN32) && !defined(_WIN64)
  auto destroy_func = reinterpret_cast<DestroyPluginFunc>(dlsym(handle, "DestroyPlugin"));
  if (destroy_func) {
    destroy_func(plugin);
  }
#else
  auto destroy_func = reinterpret_cast<DestroyPluginFunc>(GetProcAddress(static_cast<HMODULE>(handle), "DestroyPlugin"));
  if (destroy_func) {
    destroy_func(plugin);
  }
#endif
}

void CustomPassPluginManager::CloseDynamicLibrary(void *handle) {
#if !defined(_WIN32) && !defined(_WIN64)
  dlclose(handle);
#else
  FreeLibrary(static_cast<HMODULE>(handle));
#endif
}

}  // namespace opt
}  // namespace mindspore
