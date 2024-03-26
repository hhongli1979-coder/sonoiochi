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
#include <string>
#include "transform/symbol/symbol_utils.h"
#include "transform/symbol/acl_dump_symbol.h"

namespace mindspore {
namespace transform {

acldumpRegCallbackFunObj acldumpRegCallback_ = nullptr;
acldumpUnregCallbackFunObj acldumpUnregCallback_ = nullptr;

void LoadAclDumpApiSymbol(const std::string &ascend_path) {
  std::string acl_plugin_path = ascend_path + "lib64/libascend_dump.so";
  auto base_handler = GetLibHandler(acl_plugin_path);
  if (base_handler == nullptr) {
    MS_LOG(WARNING) << "Dlopen " << acl_plugin_path << " failed!" << dlerror();
    return;
  }
  acldumpRegCallback_ = DlsymAscendFuncObj(acldumpRegCallback, base_handler);
  acldumpUnregCallback_ = DlsymAscendFuncObj(acldumpUnregCallback, base_handler);
  MS_LOG(INFO) << "Load acl dump api success!";
}

}  // namespace transform
}  // namespace mindspore
