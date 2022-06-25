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

#include "plugin/device/ascend/optimizer/ffts_plus/pgm/core.h"

namespace mindspore::opt::pgm {
CoreType StringToCoreType(const string &core_type) {
  if (core_type == "AIV") return CoreType::AIV;
  if (core_type == "AIC") return CoreType::AIV;

  return CoreType::None;
}
}  // namespace mindspore::opt::pgm
