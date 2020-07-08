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
#include "tools/lite/common/common.h"
#include "tools/lite/common/file_utils.h"
#include "tools/lite/common/storage.h"
#include "tools/lite/export_lite/exporter.h"
#include "utils/log_adapter.h"
#include "tools/lite/export_lite/anf_to_fb/anf_to_fb.h"
#include "tools/lite/export_lite/anf_transform.h"
#include "utils/importer/anf_converter.h"
using namespace std;

namespace mindspore {
namespace lite {
int RunExporter(int argc, const char **argv) {
  auto flags = new exporter::Flags;
  auto status = flags->Init(argc, argv);
  if (status != 0) {
    MS_LOG(ERROR) << "converter::Flags Init failed: " << status;
    return 1;
  }
  // Load graph
  std::string modelName = flags->modelFile.substr(flags->modelFile.find_last_of(DELIM_SLASH) + 1);
  MS_LOG(INFO) << "start reading model file";

  size_t size = 0;
  char *graphBuf = ReadFile(flags->modelFile.c_str(), &size);
  if (graphBuf == nullptr) {
    MS_LOG(ERROR) << "Load graph failed";
    return 1;
  }
  auto anf_graph = AnfConverter::RunAnfConverter(graphBuf, size);
  if (anf_graph == nullptr) {
    MS_LOG(ERROR) << "Load anf model return nullptr";
    return 1;
  }
  // anf passes
  AnfTransform anfTransformer;
  FuncGraphPtr new_graph = anfTransformer.Transform(anf_graph);
  if (new_graph == nullptr) {
    MS_LOG(ERROR) << "RunAnfTransform failed";
    return 1;
  }
  schema::MetaGraphT *fb_graph = RunAnfToFb(new_graph);
  if (fb_graph == nullptr) {
    MS_LOG(ERROR) << "Export model return nullptr";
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
