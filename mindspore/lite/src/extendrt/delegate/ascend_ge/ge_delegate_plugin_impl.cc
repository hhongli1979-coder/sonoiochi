/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include <memory>
#include "extendrt/delegate/ascend_ge/ge_delegate_plugin_impl.h"
#include "extendrt/delegate/ascend_ge/ge_device_context.h"
#include "extendrt/delegate/ascend_ge/ge_utils.h"

namespace mindspore {
Status AscendGeDelegatePluginImpl::AdaptGraph(FuncGraphPtr graph) const { return GeUtils::AdaptGraph(graph); }

std::shared_ptr<AscendGEDelegate> AscendGeDelegatePluginImpl::InitGeDelegate(
  const std::shared_ptr<mindspore::Context> &context, const ConfigInfos &config_infos) {
  if (context == nullptr) {
    MS_LOG(ERROR) << "Parameter context cannot be nullptr";
    return nullptr;
  }
  auto ge_delegate = std::make_shared<mindspore::AscendGEDelegate>(context, config_infos);
  if (ge_delegate == nullptr) {
    MS_LOG(ERROR) << "Failed to create GeGraphExecutor";
    return nullptr;
  }
  return ge_delegate;
}

AscendGeDelegatePluginImpl *CreateAscendGeDelegatePluginImpl() { return new AscendGeDelegatePluginImpl(); }
}  // namespace mindspore
