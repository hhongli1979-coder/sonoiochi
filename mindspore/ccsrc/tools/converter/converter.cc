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
#include "converter.h"
#include "utils/log_adapter.h"
//#include "common/op_utils.h"
//#include "tools/common/flag_parser.h"
//#include "tools/common/storage.h"
//#include "parser/tf/tf_converter.h"
//#include "parser/caffe/caffe_converter.h"
//#include "parser/onnx/onnx_converter.h"
//#include "parser/ms/ms_converter.h"
//#include "parser/tflite/tflite_converter.h"
#include "include/inference.h"

using namespace std;

namespace mindspore {
namespace minnie {
Converter::Converter() = default;

Converter::~Converter() = default;

//GraphDefT *Converter::Convert(const converter::Flags *flag) {
//  // parse the model and weight file to generate inference data structure
//  const std::string modelFile = flag->modelFile;
//  const std::string weightFile = flag->weightFile;
//  GraphDefT *graph = modelParser->Parse(modelFile, weightFile);
//  if (graph == nullptr) {
//    MS_LOG(ERROR) << "Parser model return nullptr";
//    return nullptr;
//  }
//  // GraphDefTransform is for graph optimization(e.g., operation fusion) and
//  // quantization
//  transform->SetGraphDef(graph);
//  transform->CreateQuantizer(flag);
//  auto status = transform->Transform(*flag);
//  if (status != 0) {
//    MS_LOG(ERROR) << "Transform model failed %d", status;
//    return nullptr;
//  }
//  return graph;
//}

int RunConverter(int argc, const char **argv) {
  auto funcGraph = std::make_shared<mindspore::FuncGraph>();
  std::cout << "Converter" << std::endl;
  std::cout << "FuncGraph==========" << std::endl;
  if (funcGraph != nullptr) {
    auto p = funcGraph->add_parameter();
    if (p == nullptr) {
      std::cout << "add_parameter return nullptr" << std::endl;
      return 0;
    }
    p->set_name("123");
    std::cout << p->name() << std::endl;
    funcGraph->dump();
    std::cout << "==================" << std::endl;
  } else {
    std::cout << "Graph is nullptr" << std::endl;
  }

//  auto flags = new converter::Flags;
//  auto status = flags->Init(argc, argv);
//  if (status != 0) {
//    MS_LOG(ERROR) << "converter::Flags Init failed: %d", status;
//    return 1;
//  }
//  if (status == RET_SUCCESS_EXIT) {
//    return 0;
//  }
//  GraphDefT *graph = nullptr;
//  // todo convert to graph
//  if (graph == nullptr) {
//    MS_LOG(ERROR) << "Convert Model return nullptr, fmkType: %d", flags->fmk;
//    return 1;
//  }
////   save graph to file
//  Storage storage;
//  status = storage.Save(*graph, flags->outputFile);
//  if (status != 0) {
//    MS_LOG(ERROR) << "Save graph failed";
//    return 1;
//  }
  MS_LOG(INFO) << "CONVERT RESULT: SUCCESS!";

  return 0;
}
}  // namespace predict
}  // namespace mindspore
