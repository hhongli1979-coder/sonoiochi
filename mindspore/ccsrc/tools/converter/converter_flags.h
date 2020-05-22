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

#ifndef CONVERTER_FLAGS_H
#define CONVERTER_FLAGS_H

#include "common/flag_parser.h"
#include "common/utils.h"
#include "schema/inner/ms_generated.h"
#include "schema/inner/op_generated.h"

namespace mindspore {
namespace minnie {
namespace converter {
class Flags : public virtual mindspore::predict::FlagParser {
 public:
  Flags();

  ~Flags() override = default;

  STATUS Init(int argc, const char **argv);

 private:
  bool ValidateString(std::string pattern, std::string input);

  STATUS ValidateAwareQuantizerCLI();

  STATUS ValidateWeighQuantCLI();

 public:
  std::string modelFile;
  std::string outputFile;
  std::string fmkIn;
  FmkType fmk;
  std::string weightFile;
  std::string inputArrays;
  std::string outputArrays;
  std::string inputShapes;
  // used for quantization
  std::string quantTypeIn;
  QuantType quantType;
  std::string inferenceType;
  // used for parse aware trainning
  std::string inputInferenceTypeIn;
  mindspore::predict::DataType inputInferenceType = DataType_DT_FLOAT;
  std::string stdDev;
  std::string mean;
  // used for post-trainning-weight
  std::string quantSize;
  std::string configFile;
  bool formatTrans = true;
};
}  // namespace converter
}  // namespace predict
}  // namespace mindspore

#endif
