/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#include "tools/common/storage.h"
#include <sys/stat.h>
#include <unistd.h>
#include "flatbuffers/flatbuffers.h"
#include "src/common/log_adapter.h"
#include "src/common/file_utils.h"

namespace mindspore {
namespace lite {
int Storage::Save(const schema::MetaGraphT &graph, const std::string &outputPath, const Key &enc_key,
                  const std::string &enc_mode) {
  flatbuffers::FlatBufferBuilder builder(1024);
  auto offset = schema::MetaGraph::Pack(builder, &graph);
  builder.Finish(offset);
  schema::FinishMetaGraphBuffer(builder, offset);
  int size = builder.GetSize();
  auto content = builder.GetBufferPointer();
  if (content == nullptr) {
    MS_LOG(ERROR) << "GetBufferPointer nullptr";
    return RET_ERROR;
  }
  std::string filename = outputPath;
  if (filename.substr(filename.find_last_of(".") + 1) != "ms") {
    filename = filename + ".ms";
  }
  if (access(filename.c_str(), F_OK) == 0) {
    chmod(filename.c_str(), S_IWUSR);
  }
  std::ofstream output(filename, std::ofstream::binary);
  if (!output.is_open()) {
    MS_LOG(ERROR) << "Can not open output file: " << filename;
    return RET_ERROR;
  }

  if (enc_key.len == 0) {
    output.write((const char *)content, size);
  } else {
    if (enc_key.len > enc_key.max_key_len) {
      MS_LOG(ERROR) << "the key length exceeds maximum length: " << enc_key.max_key_len;
      return RET_ERROR;
    } else {
      size_t encrypt_len;
      auto encrypt_data = mindspore::Encrypt(&encrypt_len, reinterpret_cast<unsigned char *>(content), size,
                                             enc_key.key, enc_key.len, enc_mode);
      output.write(reinterpret_cast<const char *>(encrypt_data), encrypt_len);
      delete[] encrypt_data;
    }
  }
  output.close();
  chmod(filename.c_str(), S_IRUSR);
  return RET_OK;
}

schema::MetaGraphT *Storage::Load(const std::string &inputPath, const Key &dec_key, const std::string &dec_mode) {
  size_t size = 0;
  std::string filename = inputPath;
  if (filename.substr(filename.find_last_of(".") + 1) != "ms") {
    filename = filename + ".ms";
  }
  auto buf = ReadFile(filename.c_str(), &size);
  if (buf == nullptr) {
    MS_LOG(ERROR) << "the file buffer is nullptr";
    return nullptr;
  }

  if (dec_key.len > 0) {
    if (dec_key.len > dec_key.max_key_len) {
      MS_LOG(ERROR) << "the key length exceeds maximum length: " << dec_key.max_key_len;
      return nullptr;
    } else {
      size_t plain_data_size;
      auto plain_data = mindspore::Decrypt(&plain_data_size, reinterpret_cast<const unsigned char *>(buf), size,
                                           dec_key.key, dec_key.len, dec_mode);
      flatbuffers::Verifier verify((const uint8_t *)plain_data, plain_data_size);
      if (!schema::VerifyMetaGraphBuffer(verify)) {
        MS_LOG(ERROR) << "the buffer is invalid and failed to create meta graph, please check the dec_key and dec_mode";
        return nullptr;
      }
      auto graphDefT = schema::UnPackMetaGraph(plain_data);
      delete[] plain_data;
      return graphDefT.release();
    }
  } else {
    flatbuffers::Verifier verify((const uint8_t *)buf, size);
    if (!schema::VerifyMetaGraphBuffer(verify)) {
      MS_LOG(ERROR) << "the buffer is invalid and fail to create meta graph";
      return nullptr;
    }

    auto graphDefT = schema::UnPackMetaGraph(buf);  // TODO(liuluobin): buf_len?
    return graphDefT.release();
  }
}
}  // namespace lite
}  // namespace mindspore
