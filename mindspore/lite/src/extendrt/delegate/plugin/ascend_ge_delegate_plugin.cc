/**
 * Copyright 2022-2023 Huawei Technologies Co., Ltd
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
#include "extendrt/delegate/plugin/ascend_ge_delegate_plugin.h"
#include <string>
#include "utils/log_adapter.h"
#if !defined(_WIN32)
#include "extendrt/cxx_api/dlutils.h"
#endif

namespace mindspore::lite {
namespace {
constexpr auto kAscendGePluginSoName = "libascend_ge_delegate_plugin.so";
constexpr auto kFunCreateAscendGePluginImpl = "CreateAscendGeDelegatePluginImpl";
}  // namespace
AscendGeDelegatePlugin::AscendGeDelegatePlugin() = default;
AscendGeDelegatePlugin::~AscendGeDelegatePlugin() {
#if !defined(_WIN32)
  MS_LOG(DEBUG) << "~AscendGeExecutorPlugin() begin.";
  ge_plugin_impl_ = nullptr;
  DLSoClose(handle_);
  MS_LOG(DEBUG) << "~AscendGeExecutorPlugin() end.";
#endif
}

AscendGeDelegatePlugin &AscendGeDelegatePlugin::GetInstance() {
  static AscendGeDelegatePlugin instance;
  return instance;
}

bool AscendGeDelegatePlugin::Register() {
#if !defined(_WIN32)
  if (is_registered_) {
    return true;
  }
  auto ret = DLSoPath({"libmindspore-lite.so", "_c_lite", "tools/converter/lib"}, kAscendGePluginSoName, &plugin_path_);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "Get real path of " << kAscendGePluginSoName << " failed.";
    return false;
  }
  MS_LOG(INFO) << "Find ascend ge plugin so success, path = " << plugin_path_;
  void *function = nullptr;
  ret = DLSoOpen(plugin_path_, kFunCreateAscendGePluginImpl, &handle_, &function);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "DLSoOpen failed, so path: " << plugin_path_ << ", err: " << ret.ToString();
    return false;
  }
  auto create_plugin_impl_func = reinterpret_cast<AscendGeDelegatePluginImplBase *(*)(void)>(function);
  if (create_plugin_impl_func == nullptr) {
    MS_LOG(ERROR) << "Cast " << kFunCreateAscendGePluginImpl << " failed.";
    return false;
  }
  ge_plugin_impl_ = std::shared_ptr<AscendGeDelegatePluginImplBase>(create_plugin_impl_func());
  if (ge_plugin_impl_ == nullptr) {
    MS_LOG(ERROR) << "Create Ascend ge plugin implement failed.";
    return false;
  }
  is_registered_ = true;
  MS_LOG(INFO) << "Register Ascend ge plugin success.";
#endif
  return true;
}

void AscendGeDelegatePlugin::AdaptGraph(const FuncGraphPtr &graph) {
  MS_ASSERT(graph != nullptr);
#if !defined(_WIN32)
  if (!is_registered_ || ge_plugin_impl_ == nullptr) {
    MS_LOG(ERROR) << "The Ascend ge executor is not registered.";
    return;
  }
  (void)ge_plugin_impl_->AdaptGraph(graph);
#endif
}
}  // namespace mindspore::lite
