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

#include <vector>
#include "tools/lite/converter/converter.h"
#include "tools/lite/common/common.h"
#include "tools/lite/common/file_utils.h"
#include "ir/func_graph.h"

#include "utils/log_adapter.h"
#include "utils/load_onnx/anf_converter.h"
#include "tools/lite/converter/parser/anf/anf_to_fb.h"
#include "tools/lite/common/storage.h"
#include "parser/caffe/caffe_converter.h"
//#include "parser/onnx/onnx_converter.h"
//#include "parser/tflite/tflite_converter.h"
using namespace std;

#include "tools/lite/converter/anf_transform.h"
#include "tools/lite/converter/parser/anf/anf_to_fb.h"

namespace mindspore {
namespace lite {
Converter::Converter() = default;

Converter::~Converter() = default;

GraphDefT *Converter::Convert(const converter::Flags *flag) {
 // parse the model and weight file to generate inference data structure
 const std::string modelFile = flag->modelFile;
 const std::string weightFile = flag->weightFile;
 GraphDefT *graph = modelParser->Parse(modelFile, weightFile);
 if (graph == nullptr) {
   MS_LOG(ERROR) << "Parser model return nullptr";
   return nullptr;
 }
 // GraphDefTransform is for graph optimization(e.g., operation fusion) and
 // quantization
//  transform->SetGraphDef(graph);
//  transform->CreateQuantizer(flag);
//  auto status = transform->Transform(*flag);
//  if (status != 0) {
//    MS_LOG(ERROR) << "Transform model failed " << status;
//    return nullptr;
//  }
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
  GraphDefT *fb_graph = nullptr;
  switch (flags->fmk) {
      case FmkType_CAFFE: {
        MS_LOG(INFO) << "Enter Caffe";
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
    case FmkType_MS: {
      size_t size = 0;
      char *graphBuf = ReadFile(flags->modelFile.c_str(), &size);
      if (graphBuf == nullptr) {
        MS_LOG(ERROR) << "Load graph failed while running %s", modelName.c_str();
        return 1;
      }
      auto anf_graph = lite::AnfConverter::RunAnfConverter(graphBuf, size);
      //status = lite::RunAnfToFb(*anf_graph, fb_graph);

      ///////////////// here
      // fb -> anf: int RunBuildAnfGraph(const char *buf, size_t size, FuncGraphPtr old_graph)
      //MinnieBuildGraph minnieBuildGraph;
      //minnieBuildGraph.Build(graph);
      //auto old_graph = minnieBuildGraph.CreateFromBuf(buf, size);

      // anf_transform: Transform(const FuncGraphPtr kg, FuncGraphPtr new_graph)
      AnfTransform anfTransformer;
      FuncGraphPtr new_graph = anfTransformer.Transform(anf_graph);

      //anf -> fb: int RunAnfToFb(FuncGraph &funcGraph, GraphDefT *graph)
      AnfToFb anfToFb;
      GraphDefT *out_graph = new GraphDefT;
      status = anfToFb.Convert(*new_graph, out_graph);
      break;
    }
    default: {
      MS_LOG(ERROR) << "Unsupported fmkType: " << flags->fmk;
      return 1;
    }

  }
  ////   save graph to file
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
