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

#include "tools/lite/converter/parser/anf/anf_model_parser.h"
#include <vector>
#include <iostream>
#include <utility>
#include "utils/load_onnx/anf_converter.h"
#include "tools/lite/converter/anf_transform.h"
#include "tools/lite/converter/parser/anf/anf_to_fb.h"
#include "tools/lite/common/file_utils.h"

namespace mindspore {
namespace lite {
AnfModelParser::AnfModelParser() {}

AnfModelParser::~AnfModelParser() {}

GraphDefT *AnfModelParser::Parse(const std::string &modelFile, const std::string &weightFile) {
  std::unique_ptr<GraphDefT> graph(new GraphDefT());

  size_t size = 0;
  char *graphBuf = ReadFile(modelFile.c_str(), &size);
  if (graphBuf == nullptr) {
    MS_LOG(ERROR) << "Load graph failed";
    return nullptr;
  }
  // load onnx
  auto anf_graph = lite::AnfConverter::RunAnfConverter(graphBuf, size);
  if (anf_graph == nullptr) {
    MS_LOG(ERROR) << "RunAnfConverter failed";
    return nullptr;
  }
  // anf pass
  AnfTransform anfTransformer;
  FuncGraphPtr new_graph = anfTransformer.Transform(anf_graph);
  if (new_graph == nullptr) {
    MS_LOG(ERROR) << "RunAnfTransform failed";
    return nullptr;
  }
  // anf 2 fb
  auto *graphDef = new lite::GraphDefT();
  auto status = lite::RunAnfToFb(*new_graph, graphDef);

  return graphDef;
}

FuncGraphPtr AnfModelParser::Parse2Anf(const std::string &modelFile, const std::string &weightFile) {
  size_t size = 0;
  char *graphBuf = ReadFile(modelFile.c_str(), &size);
  if (graphBuf == nullptr) {
    MS_LOG(ERROR) << "Load graph failed";
    return nullptr;
  }
  // load onnx
  auto anf_graph = lite::AnfConverter::RunAnfConverter(graphBuf, size);
  if (anf_graph == nullptr) {
    MS_LOG(ERROR) << "RunAnfConverter failed";
    return nullptr;
  }
  return anf_graph;
}
}  // namespace lite
}  // namespace mindspore
