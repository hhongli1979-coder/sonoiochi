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

#include "common/storage.h"
#include "flatbuffers/flatbuffers.h"
#include "common/mslog.h"
#include "common/file_utils.h"
#include "storage.h"

namespace mindspore {
namespace minnie {
int Storage::Save(const GraphDefT &graph, const std::string &outputPath) {
  flatbuffers::FlatBufferBuilder builder(1024);
  auto offset = GraphDef::Pack(builder, &graph);
  builder.Finish(offset);
  int size = builder.GetSize();
  auto content = builder.GetBufferPointer();
  if (content == nullptr) {
    MS_LOGE("GetBufferPointer nullptr");
    return RET_ERROR;
  }
  std::string realPath = RealPath(outputPath.c_str());
  if (realPath.empty()) {
    MS_LOGE("Output file path '%s' is not valid", outputPath.c_str());
    return RET_ERROR;
  }

  std::ofstream output(realPath + ".ms", std::ofstream::binary);
  if (!output.is_open()) {
    MS_LOGE("ofstream open failed");
    return RET_ERROR;
  }
  output.write((const char *)content, size);
  output.close();
  return RET_OK;
}

GraphDefT *Storage::Load(const std::string &inputPath) {
  size_t size;
  auto buf = ReadFile(inputPath.c_str(), &size);
  if (buf == nullptr) {
    MS_LOGE("the file buffer is nullptr");
    return nullptr;
  }

  flatbuffers::Verifier verify((const uint8_t *)buf, size);
  if (false == VerifyGraphDefBuffer(verify)) {
    MS_LOGE("the buffer is invalid and fail to create graph");
    return nullptr;
  }

  auto graphDefT = mindspore::minnie::UnPackGraphDef(buf);
  return graphDefT.release();
}
}  // namespace minnie
}  // namespace mindspore
