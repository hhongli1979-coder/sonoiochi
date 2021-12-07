/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include <fstream>
#include <string.h>
#include <string>
#include <algorithm>
#include <climits>
#include "obfuscator_flags.h"


namespace mindspore {
namespace lite {
namespace obfuscator {
Flags::Flags() {
  AddFlag(&Flags::modelFile, "modelFile",
          "Input model file path. MS: *.ms", "");
  AddFlag(&Flags::outputFile, "outputFile", "Output model file path. Will add .ms automatically", "");
  AddFlag(&Flags::obfDegree, "obfDegree", "Degree to obfuscate the input model.", 0.2);
}

int Flags::Init(int argc, const char **argv) {
  Option<std::string> err = this->ParseFlags(argc, argv);
  if (err.IsSome()) {
    std::cerr << err.Get();
    std::cerr << this->Usage() << std::endl;
    return RET_ERROR;
  }

  if (this->help) {
    std::cerr << this->Usage() << std::endl;
    return RET_SUCCESS_EXIT;
  }
  if (this->modelFile.empty()) {
    std::cerr << "INPUT MISSING: model file path is necessary.";
    return RET_ERROR;
  }
  if (this->outputFile.empty()) {
    std::cerr << "INPUT MISSING: output file path is necessary.";
    return RET_ERROR;
  }
  
  if (this->outputFile.rfind('/') == this->outputFile.length() - 1) {
    std::cerr << "INPUT ILLEGAL: outputFile must be a valid file path.";
    return RET_ERROR;
  }
  
  auto status = ValidateDegree(this->obfDegree);
  if (status != RET_OK) {
    std::cerr << "INPUT ILLEGAL: obfDegree is not a valid flag.";
    return status;
  }
  status = JudgeFileExist(this->modelFile.c_str());
  if (status != RET_OK) {
    std::cerr << "INPUT ILLEGAL: file[" << this->modelFile << "] does not exist.";
    return status;
  }
  return RET_OK;
}

int Flags::JudgeFileExist(const char* path) {
  auto resolved_path = std::make_unique<char[]>(PATH_MAX);
  if (resolved_path == nullptr) {
    MS_LOG(ERROR) << "new resolved_path failed";
    return RET_INPUT_PARAM_INVALID;
  }
#ifdef _WIN32
  char *real_path = _fullpath(resolved_path.get(), path, 1024);
#else
  char *real_path = realpath(path, resolved_path.get());
#endif
  if (real_path == nullptr || strlen(real_path) == 0) {
    MS_LOG(ERROR) << "file path is not valid : " << path;
    return RET_INPUT_PARAM_INVALID;
  }
  std::string res = resolved_path.get();
  std::ifstream fin(res);
  if (!fin.good()) {
    return RET_INPUT_PARAM_INVALID;
  }
  return RET_OK;
}

int Flags::ValidateDegree(float degree) {
  if (degree <= 0 || degree > 1){
    return RET_INPUT_PARAM_INVALID;
  }
  return RET_OK;
}
} // namespace obfuscator
} // namespace lite
} // namespace mindspore
