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

#include "tools/converter/micro/coder/generator/component/component.h"
#include <string>
#include <cstring>

namespace mindspore::lite::micro {
char *kInputPrefixName;
char *kOutputPrefixName;
char *kWeightPrefixName;
char *kBufferPrefixName;
char *kBufferPrefixNameAdd;

char *ModifyPrefixName(char *name, int model_marker, const std::string &prefix) {
  if (name != nullptr) {
    free(name);
    name = nullptr;
  }
  std::string variable_prefix_name = "m" + std::to_string(model_marker) + prefix;
  name = static_cast<char *>(malloc((variable_prefix_name.size() + 1) * sizeof(char)));
  memcpy(name, variable_prefix_name.data(), variable_prefix_name.size() * sizeof(char));
  name[variable_prefix_name.size()] = '\0';
  return name;
}

void InitGlobalVariable(int model_marker) {
  kInputPrefixName = ModifyPrefixName(kInputPrefixName, model_marker, "_input");
  kOutputPrefixName = ModifyPrefixName(kOutputPrefixName, model_marker, "_output");
  kWeightPrefixName = ModifyPrefixName(kWeightPrefixName, model_marker, "_weight");
  kBufferPrefixName = ModifyPrefixName(kBufferPrefixName, model_marker, "_buffer");
  kBufferPrefixNameAdd = ModifyPrefixName(kBufferPrefixNameAdd, model_marker, "_buffer + ");
}
}  // namespace mindspore::lite::micro
