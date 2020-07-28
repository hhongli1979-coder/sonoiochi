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

#ifndef PREDICT_COMMON_STORAGE_H_
#define PREDICT_COMMON_STORAGE_H_

#include <fstream>
#include <string>
#include "include/errorcode.h"
#include "flatbuffers/flatbuffers.h"
#include "schema/inner/model_generated.h"

namespace mindspore {
namespace lite {
class Storage {
 public:
  int Save(const schema::MetaGraphT &graph, const std::string &outputPath);

  schema::MetaGraphT *Load(const std::string &inputPath);
};
}  // namespace lite
}  // namespace mindspore
<<<<<<< HEAD:mindspore/lite/tools/converter/common/storage.h

#endif  // PREDICT_COMMON_STORAGE_H_
=======
#endif  // MS_ONNX_DECONV_PARSER_H

>>>>>>> upstream/lite:mindspore/lite/tools/converter/parser/onnx/onnx_deconv_parser.h
