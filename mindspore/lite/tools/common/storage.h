/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_TOOLS_COMMON_STORAGE_H
#define MINDSPORE_LITE_TOOLS_COMMON_STORAGE_H

#include <fstream>
#include <string>
#include "include/errorcode.h"
#include "flatbuffers/flatbuffers.h"
#include "schema/inner/model_generated.h"
#include "include/api/serialization.h"
#include "crypto/crypto.h"

namespace mindspore {
namespace lite {
class Storage {
 public:
  static int Save(const schema::MetaGraphT &graph, const std::string &outputPath, const Key &enc_key = Key(),
                  const std::string &enc_mode = std::string("AES-GCM"));

  static schema::MetaGraphT *Load(const std::string &inputPath, const Key &dec_key = Key(),
                                  const std::string &dec_mode = std::string("AES-GCM"));
};
}  // namespace lite
}  // namespace mindspore

#endif  // MINDSPORE_LITE_TOOLS_COMMON_STORAGE_H
