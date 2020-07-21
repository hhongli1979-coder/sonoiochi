/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include <iostream>
#include <cstdlib>
#include <climits>
#include <string>
#include "mindspore/lite/tools/common/errorcode.h"
#include "mindspore/lite/tools/common/mslog.h"

namespace mindspore {
namespace lite {
bool IsPrint(int level) {
  static int env = static_cast<int>(std::strtol(std::getenv("MSLOG") ? std::getenv("MSLOG") : "2", nullptr, 0));
  if (env == INT_MIN || env == INT_MAX) {
    env = INFO;
    // enable the SP for binscope checking
    std::string errorStr = "env exceeded the value that type int is able to represent";
    //MS_LOGE("%s", errorStr.c_str());
  }

  return level >= env;
}
}  // namespace predict
}  // namespace mindspore
