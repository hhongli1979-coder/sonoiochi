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

#ifndef MINDSPORE_LITE_TOOLS_OBFUSCATOR_OBFUSCATOR_FLAGS_H
#define MINDSPORE_LITE_TOOLS_OBFUSCATOR_OBFUSCATOR_FLAGS_H

#include "tools/common/flag_parser.h"
#include <string>

namespace mindspore {
namespace lite {
namespace obfuscator {
class Flags : public virtual mindspore::lite::FlagParser {
public:
  Flags();
  
  ~Flags() override = default;
  
  int Init(int argc, const char **argv);

private:
  bool ValidateString(std::string pattern, std::string input);
  int  ValidateDegree(float degree);
  int  JudgeFileExist(const char* path);

public:
  std::string modelFile;
  std::string outputFile;
  std::string encryptFile;
  std::string decryptFile;
  float obfDegree;
  std::string encryptMetaDataIn;
  bool encryptMetaData = false;
};
}  // namespace obfuscator
}  // namespace lite
}  // namespace mindspore

#endif //MINDSPORE_LITE_TOOLS_OBFUSCATOR_OBFUSCATOR_FLAGS_H
