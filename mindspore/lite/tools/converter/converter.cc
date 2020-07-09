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

#include <vector>
#include "mindspore/lite/tools/converter/converter.h"
#include "mindspore/lite/tools/converter/converter_flags.h"
#include "mindspore/lite/tools/common/common.h"
#include "mindspore/lite/tools/common/file_utils.h"
#include "ir/func_graph.h"

#include "utils/log_adapter.h"
#include "mindspore/lite/tools/common/storage.h"
#include "parser/caffe/caffe_converter.h"
#include "parser/ms/ms_converter.h"

using namespace std;

namespace mindspore {
namespace lite {
using FmkType = converter::FmkType;
Converter::Converter() = default;

Converter::~Converter() = default;

MetaGraphT *Converter::Convert(const converter::Flags *flag) {
  // parse the model and weight file to generate inference data structure
  const std::string modelFile = flag->modelFile;
  const std::string weightFile = flag->weightFile;
  MetaGraphT *graph = modelParser->Parse(modelFile, weightFile);
  if (graph == nullptr) {
    MS_LOG(ERROR) << "Parser model return nullptr";
    return nullptr;
  }

  // load anf
  // anf pass (fusion, const fold)
  // anf -- fb

  // transform
  transform->SetGraphDef(graph);
  //  transform->CreateQuantizer(flag);
  auto status = transform->Transform(*flag);
  if (status != 0) {
    MS_LOG(ERROR) << "FBTransform model failed " << status;
    return nullptr;
  }
  return graph;
}

int RunConverter(int argc, const char **argv) {
  auto flags = new converter::Flags;
  auto status = flags->Init(argc, argv);
  if (status != 0) {
    MS_LOG(ERROR) << "converter::Flags Init failed: " << status;
    return 1;
  }
  // Load graph
  std::string modelName = flags->modelFile.substr(flags->modelFile.find_last_of(DELIM_SLASH) + 1);
  MS_LOG(INFO) << "start reading model file";
  //  if (status == RET_SUCCESS_EXIT) {
  //    return 0;
  //  }
  //  if (fb_graph == nullptr) {
  //    MS_LOG(ERROR) << "Convert Model return nullptr, fmkType: %d", flags->fmk;
  //    return 1;
  //  }
  MetaGraphT *fb_graph = nullptr;
  switch (flags->fmk) {
    case FmkType::FmkType_CAFFE: {
      CaffeConverter caffeConverter;
      fb_graph = caffeConverter.Convert(flags);
    } break;
      //    case FmkType_ONNX: {
      //      OnnxConverter onnxConverter;
      //      fb_graph = onnxConverter.Convert(flags);
      //    } break;
      //    case FmkType_TFLITE: {
      //      TfliteConverter tfLiteConverter;
      //      fb_graph = tfLiteConverter.Convert(flags);
      //    } break;
    case FmkType::FmkType_MS: {
      MSConverter msConverter;
      fb_graph = msConverter.Convert(flags);
      break;
    }
    default: {
      MS_LOG(ERROR) << "Unsupported fmkType: " << flags->fmk;
      return 1;
    }
  }
  if (fb_graph == nullptr) {
    MS_LOG(ERROR) << "Convert model return nullptr";
    return 1;
  }

  //   save graph to file
  Storage storage;
  status = storage.Save(*fb_graph, flags->outputFile);
  if (status != 0) {
    MS_LOG(ERROR) << "Save graph failed";
    return 1;
  }
  MS_LOG(INFO) << "CONVERT RESULT: SUCCESS!";

  return 0;
}
}  // namespace lite
}  // namespace mindspore
