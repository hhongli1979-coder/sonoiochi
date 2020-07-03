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

#ifndef EXPORTER_FLAGS_H
#define EXPORTER_FLAGS_H

#include "tools/lite/common/flag_parser.h"
#include "exporter/schema/inner/ms_generated.h"

namespace mindspore {
namespace lite {
namespace exporter {
class Flags : public virtual FlagParser {
 public:
  Flags();

  ~Flags() override = default;

  int Init(int argc, const char **argv);

 private:
  bool ValidateString(std::string pattern, std::string input);

 public:
  std::string modelFile;
  std::string outputFile;
};
}  // namespace exporter
}  // namespace lite
}  // namespace mindspore

#endif
