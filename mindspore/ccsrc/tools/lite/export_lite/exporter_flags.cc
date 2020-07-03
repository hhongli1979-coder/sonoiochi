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

#include <regex>
#include <string>
#include "tools/lite/export_lite/exporter_flags.h"

using namespace std;

namespace mindspore {
namespace lite {
namespace exporter {
Flags::Flags() {
  AddFlag(&Flags::modelFile, "modelFile",
          "Input model file path. TF: *.pb | CAFFE: *.prototxt | ONNX: *.onnx | MS: *.ms", "");
  AddFlag(&Flags::outputFile, "outputFile", "Output model file path. Will add .ms automatically", "");
}

int Flags::Init(int argc, const char **argv) {
  Option<std::string> err = this->ParseFlags(argc, argv);

  if (err.IsSome()) {
    MS_LOG(ERROR) << err.Get();
    std::cerr << this->Usage() << std::endl;
    return 1;
  }

  if (this->help) {
    std::cerr << this->Usage() << std::endl;
    return 0;
  }
  if (this->modelFile.empty()) {
    MS_LOG(ERROR) << "INPUT MISSING: model file path is necessary";
    return 1;
  }
  if (this->outputFile.empty()) {
    MS_LOG(ERROR) << "INPUT MISSING: output file path is necessary";
    return 1;
  }

  if (this->outputFile.rfind('/') == this->outputFile.length() - 1) {
    MS_LOG(ERROR) << "INPUT ILLEGAL: outputFile must be a valid file path";
    return 1;
  }
  return 0;
}
}  // namespace converter
}  // namespace lite
}  // namespace mindspore
