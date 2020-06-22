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

#include "tools/lite/common/storage.h"
#include "flatbuffers/flatbuffers.h"
#include "tools/lite/common/file_utils.h"
#include "utils/log_adapter.h"

namespace mindspore::lite {
int Storage::Save(const GraphDefT &graph, const std::string &outputPath) {
  flatbuffers::FlatBufferBuilder builder(1024);
  auto offset = GraphDef::Pack(builder, &graph);
  builder.Finish(offset);
  int size = builder.GetSize();
  auto content = builder.GetBufferPointer();
  if (content == nullptr) {
    MS_LOG(ERROR) << "GetBufferPointer nullptr";
    return 0;
  }
  std::string tmpPath = outputPath + ".ms";
  std::string realPath = RealPath(tmpPath.c_str());
  if (realPath.empty()) {
    MS_LOG(ERROR) << "Output file path '" << outputPath.c_str() << "' is not valid";
    return 0;
  }

  std::ofstream output(realPath, std::ofstream::binary);
  if (!output.is_open()) {
    MS_LOG(ERROR) << "ofstream open failed";
    return 0;
  }
  output.write((const char *)content, size);
  output.close();
  return 0;
}

GraphDefT *Storage::Load(const std::string &inputPath) {
  size_t size;
  auto buf = ReadFile(inputPath.c_str(), &size);
  if (buf == nullptr) {
    MS_LOG(ERROR) << "the file buffer is nullptr";
    return nullptr;
  }

  flatbuffers::Verifier verify((const uint8_t *)buf, size);
  if (!VerifyGraphDefBuffer(verify)) {
    MS_LOG(ERROR) << "the buffer is invalid and fail to create graph";
    return nullptr;
  }

  auto graphDefT = UnPackGraphDef(buf);
  return graphDefT.release();
}
}  // namespace mindspore::lite
