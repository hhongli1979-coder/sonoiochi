/**
 * Copyright 2021-2023 Huawei Technologies Co., Ltd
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

#include "utils/crypto.h"
#include <regex>
#include <vector>
#include <unordered_set>
#include <fstream>
#include <algorithm>
#include "utils/log_adapter.h"
#include "utils/convert_utils_base.h"

namespace mindspore {
bool IsCipherFile(const std::string &file_path) {
  std::ifstream fid(file_path, std::ios::in | std::ios::binary);
  if (!fid) {
    MS_LOG(ERROR) << "Failed to open file " << file_path;
    return false;
  }
  std::vector<char> int_buf(sizeof(int32_t));
  fid.read(int_buf.data(), static_cast<int64_t>(sizeof(int32_t)));
  fid.close();
  if (int_buf.size() < sizeof(int32_t)) {
    MS_LOG(ERROR) << "Length of byteArray is " << int_buf.size() << ", less than sizeof(int32_t): 4.";
    return false;
  }
  Byte *byte_array = reinterpret_cast<Byte *>(int_buf.data());
  auto flag = *(reinterpret_cast<const int32_t *>(byte_array));
  return static_cast<unsigned int>(flag) == GCM_MAGIC_NUM || static_cast<unsigned int>(flag) == CBC_MAGIC_NUM;
}

bool IsCipherFile(const Byte *model_data) {
  MS_EXCEPTION_IF_NULL(model_data);
  std::vector<Byte> int_buf;
  int_buf.assign(model_data, model_data + sizeof(int32_t));
  if (int_buf.size() < sizeof(int32_t)) {
    MS_LOG(ERROR) << "Length of byteArray is " << int_buf.size() << ", less than sizeof(int32_t): 4.";
    return false;
  }
  auto flag = *(reinterpret_cast<const int32_t *>(int_buf.data()));
  return static_cast<unsigned int>(flag) == GCM_MAGIC_NUM || static_cast<unsigned int>(flag) == CBC_MAGIC_NUM;
}
}  // namespace mindspore
