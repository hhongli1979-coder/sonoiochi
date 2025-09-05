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

#ifndef MINDSPORE_CCSRC_BACKEND_COMMON_CUSTOM_PASS_CUSTOM_PASS_PLUGIN_H_
#define MINDSPORE_CCSRC_BACKEND_COMMON_CUSTOM_PASS_CUSTOM_PASS_PLUGIN_H_

#include <memory>
#include <string>
#include <vector>
#include <map>
#include "include/backend/optimizer/pass.h"
#include "include/backend/optimizer/pass_manager.h"
#include "include/backend/optimizer/graph_optimizer.h"
#include "ms_extension/common/visible.h"

namespace mindspore {
namespace opt {

// 插件接口基类
class EXTENSION_EXPORT CustomPassPlugin {
 public:
  virtual ~CustomPassPlugin() = default;

  // 获取插件名称
  virtual std::string GetPluginName() const = 0;

  // 获取插件版本
  virtual std::string GetPluginVersion() const = 0;

  // 获取插件描述
  virtual std::string GetPluginDescription() const = 0;

  // 注册自定义pass到PassManager
  virtual void RegisterPasses(std::shared_ptr<PassManager> pass_manager) = 0;

  // 插件初始化
  virtual bool Initialize() = 0;

  // 插件清理
  virtual void Cleanup() = 0;

  // 检查插件是否启用
  virtual bool IsEnabled() const = 0;

  // 设置插件启用状态
  virtual void SetEnabled(bool enabled) = 0;

  // 获取插件优先级（数字越小优先级越高）
  virtual int GetPriority() const = 0;
};

// 插件管理器
class EXTENSION_EXPORT CustomPassPluginManager {
 public:
  static CustomPassPluginManager& GetInstance() {
    static CustomPassPluginManager instance;
    return instance;
  }

  // 加载插件
  bool LoadPlugin(const std::string &plugin_path, const std::string &pass_name, const std::string &device = "all");

  // 卸载插件
  void UnloadPlugin(const std::string &plugin_name);

  // 卸载所有插件
  void UnloadAllPlugins();

  // 获取所有插件
  std::vector<std::shared_ptr<CustomPassPlugin>> GetAllPlugins();

  // 获取指定插件
  std::shared_ptr<CustomPassPlugin> GetPlugin(const std::string &plugin_name);

  // 注册pass到优化器（支持设备过滤）
  void RegisterPassesToOptimizer(std::shared_ptr<GraphOptimizer> optimizer, const std::string &device = "all");

  // 从目录加载所有插件
  bool LoadPluginsFromDirectory(const std::string &directory_path, const std::string &device = "all");

  // 检查插件是否已加载
  bool IsPluginLoaded(const std::string &plugin_name) const;

  // 获取已加载的插件列表
  std::vector<std::string> GetLoadedPluginNames() const;

 private:
  CustomPassPluginManager() = default;
  ~CustomPassPluginManager() = default;

  // 禁用拷贝和赋值
  CustomPassPluginManager(const CustomPassPluginManager&) = delete;
  CustomPassPluginManager& operator=(const CustomPassPluginManager&) = delete;

  // 插件函数类型别名
  using CreatePluginFunc = CustomPassPlugin *(*)();
  using DestroyPluginFunc = void (*)(CustomPassPlugin *);

  // 内部插件卸载函数，用于抽取重复的清理逻辑
  void UnloadPluginInternal(const std::string &plugin_name);

  // 跨平台动态库操作函数，用于封装平台差异
  void *LoadDynamicLibrary(const std::string &plugin_path);
  CreatePluginFunc GetCreatePluginFunction(void *handle, const std::string &plugin_path);
  void DestroyPluginInstance(void *handle, CustomPassPlugin *plugin);
  void CloseDynamicLibrary(void *handle);

  std::map<std::string, std::shared_ptr<CustomPassPlugin>> plugins_;
  std::map<std::string, void *> plugin_handles_;
  std::map<std::string, std::string> pass_device_map_;  // pass_name -> device
};

// 插件配置结构
struct EXTENSION_EXPORT PluginConfig {
  std::string name;
  std::string path;
  bool enabled = true;
  int priority = 100;
  std::map<std::string, std::string> parameters;
};

// 插件配置管理器
class EXTENSION_EXPORT PluginConfigManager {
 public:
  static PluginConfigManager& GetInstance() {
    static PluginConfigManager instance;
    return instance;
  }

  // 从文件加载配置
  bool LoadConfigFromFile(const std::string &config_file);

  // 从环境变量加载配置
  bool LoadConfigFromEnvironment();

  // 获取插件配置
  std::vector<PluginConfig> GetPluginConfigs() const;

  // 设置插件配置
  void SetPluginConfigs(const std::vector<PluginConfig> &configs);

  // 保存配置到文件
  bool SaveConfigToFile(const std::string &config_file) const;

 private:
  PluginConfigManager() = default;
  ~PluginConfigManager() = default;

  // 禁用拷贝和赋值
  PluginConfigManager(const PluginConfigManager&) = delete;
  PluginConfigManager& operator=(const PluginConfigManager&) = delete;

  std::vector<PluginConfig> configs_;
};

}  // namespace opt
}  // namespace mindspore

// 插件导出宏
#define EXPORT_CUSTOM_PASS_PLUGIN(PluginClass)                                                     \
  extern "C" {                                                                                     \
  EXTENSION_EXPORT mindspore::opt::CustomPassPlugin *CreatePlugin() { return new PluginClass(); }  \
  EXTENSION_EXPORT void DestroyPlugin(mindspore::opt::CustomPassPlugin *plugin) { delete plugin; } \
  EXTENSION_EXPORT const char *GetPluginName() { return #PluginClass; }                            \
  }

#endif  // MINDSPORE_CCSRC_BACKEND_COMMON_CUSTOM_PASS_CUSTOM_PASS_PLUGIN_H_
