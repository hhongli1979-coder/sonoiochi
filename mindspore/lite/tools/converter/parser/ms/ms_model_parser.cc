/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "mindspore/lite/tools/converter/parser/ms/ms_model_parser.h"
#include "mindspore/lite/tools/common/storage.h"
#include <iostream>

namespace mindspore {
namespace lite {
MsModelParser::MsModelParser() {}

MsModelParser::~MsModelParser() {}

GraphDefT *MsModelParser::Parse(const std::string &modelFile, const std::string &weightFile) {
  Storage storage;
  return storage.Load(modelFile);
}
}  // namespace lite
}  // namespace mindspore
