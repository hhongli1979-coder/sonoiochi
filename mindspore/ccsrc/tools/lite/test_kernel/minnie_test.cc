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

#include <cstdio>
#include "utils/minnie_build_graph.h"
#include <fstream>

char *ReadFile(size_t *size) {
  std::ifstream ifs("/home/roger/ms_dev/single_conv.ms");
  if (!ifs.good()) {
    MS_LOG(EXCEPTION) << "ms model file is not exist";
  }

  if (!ifs.is_open()) {
    MS_LOG(EXCEPTION) << "open ms model failed";
  }

  ifs.seekg(0, std::ios::end);
  *size = ifs.tellg();
  std::unique_ptr<char> buf(new (std::nothrow) char[*size]);
  if (buf == nullptr) {
    ifs.close();
    MS_LOG(EXCEPTION) << "malloc failed";
  }

  ifs.seekg(0, std::ios::beg);
  ifs.read(buf.get(), *size);
  ifs.close();

  return buf.release();
}


int main(int argc, const char **argv) {
  size_t size;
  char *buff = ReadFile(&size);
  mindspore::minnie::MinnieBuildGraph bg;
  bg.CreateFromBuf(buff, size);

  return 0;
}
