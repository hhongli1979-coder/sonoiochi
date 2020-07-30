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

#ifndef MINDSPORE_CCSRC_TOOLS_LITE_CONVERTER_IMPORTER_MINDSPORE_IMPORTER_H_
#define MINDSPORE_CCSRC_TOOLS_LITE_CONVERTER_IMPORTER_MINDSPORE_IMPORTER_H_

#include <string>
#include <memory>
#include "mindspore/lite/tools/converter/converter.h"
#include "tools/converter/proto/onnx.pb.h"

namespace mindspore::lite {
class MindsporeImporter : public Converter {
 public:
  MindsporeImporter(onnx::ModelProto *onnx_model, FuncGraphPtr func_graph);

  ~MindsporeImporter() override = default;
};
}  // namespace mindspore::lite

#endif  // MINDSPORE_CCSRC_TOOLS_LITE_CONVERTER_IMPORTER_MINDSPORE_IMPORTER_H_

