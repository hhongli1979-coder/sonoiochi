git a/**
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

#include "tools/lite/common/file_utils.h"
#include <stdlib.h>
#include <fcntl.h>
#include <climits>
#include <cmath>
#include "securec/include/securec.h"

namespace mindspore {
namespace lite {
#define MAX_FILENAME_LEN 1024
char *ReadFile(const char *file, size_t *size) {
  if (file == nullptr) {
    // MS_LOG(ERROR)("file is nullptr");
    return nullptr;
  }
  MS_ASSERT(size != nullptr);
  std::string realPath = RealPath(file);
  std::ifstream ifs(realPath);
  if (!ifs.good()) {
    // MS_LOG(ERROR)("file: %s is not exist", realPath.c_str());
    return nullptr;
  }

  if (!ifs.is_open()) {
    // MS_LOG(ERROR)("file: %s open failed", realPath.c_str());
    return nullptr;
  }

  ifs.seekg(0, std::ios::end);
  *size = ifs.tellg();
  std::unique_ptr<char> buf(new (std::nothrow) char[*size]);
  if (buf == nullptr) {
    // MS_LOG(ERRO5R)("malloc buf failed, file:%s", realPath.c_str());
    ifs.close();
    return nullptr;
  }

  ifs.seekg(0, std::ios::beg);
  ifs.read(buf.get(), *size);
  ifs.close();

  return buf.release();
}

std::string RealPath(const char *path) {
  if (path == nullptr) {
    MS_LOG(ERROR) << "path is nullptr";
    return "";
  }
  if ((strlen(path)) >= PATH_MAX) {
    MS_LOG(ERROR) << "path is too long";
    return "";
  }
  MS_LOG(INFO) << "=====string lens: ====" << strlen(path);
  std::shared_ptr<char> resolvedPath(new (std::nothrow) char[PATH_MAX]{0});
  if (resolvedPath == nullptr) {
    MS_LOG(ERROR) << "new resolvedPath failed";
    return "";
  }
  MS_LOG(INFO) << "=====real path : " << std::string(path);
  std::string realPath = realpath(path, resolvedPath.get());
  if (realPath.empty()) {
    MS_LOG(ERROR) << "Proto file path is  not valid";
    return "";
  }
  MS_LOG(INFO) << "=====string lens: ====" << strlen(path);
  std::string res = resolvedPath.get();

  return res;
}

int WriteToBin(const std::string &file_path, void *data, size_t size) {
  std::ofstream out_file;

  out_file.open(file_path.c_str(), std::ios::binary);
  if (!out_file.good()) {
    return -1;
  }

  if (!out_file.is_open()) {
    out_file.close();
    return -1;
  }
  out_file.write(reinterpret_cast<char *>(data), size);
  return 0;
}

void CompareOutput(float *output_data, std::string file_path) {
  size_t output_size;
  auto ground_truth = reinterpret_cast<float *>(mindspore::lite::ReadFile(file_path.c_str(), &output_size));
  size_t output_num = output_size / sizeof(float);
  printf("output num : %zu\n", output_num);

  float error = 0;
  for (size_t i = 0; i < output_num; i++) {
    float abs = fabs(output_data[i] - ground_truth[i]);
    if (abs > 0.00001) {
      error += abs;
    }
  }
  error /= output_num;
  if (error < 0.005) {
    printf("Congratulations!! Output is equal to ground truth !\n");
    printf("bias: %f %%\n", error * 100);
  } else {
    printf("has accuracy error!\n");
    printf("%f %%\n", error * 100);
  }
}

void CompareOutput(uint8_t *output_data, std::string file_path) {
  size_t output_size;
  auto ground_truth = reinterpret_cast<float *>(mindspore::lite::ReadFile(file_path.c_str(), &output_size));
  size_t output_num = output_size / sizeof(uint8_t);
  printf("output num : %zu\n", output_num);

  float error = 0;
  for (size_t i = 0; i < output_num; i++) {
    float abs = fabs(output_data[i] - ground_truth[i]);
    if (abs > 0.00001) {
      error += abs;
    }
  }
  error /= output_num;
  if (error < 0.005) {
    printf("Congratulations!! Output is equal to ground truth !\n");
    printf("bias: %f %%\n", error * 100);
  } else {
    printf("has accuracy error!\n");
    printf("%f %%\n", error * 100);
  }
}
// std::string GetAndroidPackageName() {
//  static std::string packageName;
//
//  if (!packageName.empty()) {
//    return packageName;
//  }
//
//  char cmdline[MAX_FILENAME_LEN] = {0};
//  int fd = open("/proc/self/cmdline", O_RDONLY);
//
//  if (fd >= 0) {
//    char ch;
//    int i = 0;
//    while (read(fd, &ch, sizeof(ch)) > 0 && !isspace(ch)) {
//      if (':' == ch) {
//        break;
//      }
//
//      if (('/' == ch) || ('\\' == ch)) {
//        (void)memset(cmdline, 0, sizeof(cmdline));
//        i = 0;
//      } else {
//        cmdline[i] = ch;
//        i++;
//      }
//    }
//    close(fd);
//  }
//  packageName = std::string(cmdline);
//  return packageName;
//}

// std::string GetAndroidPackagePath() {
//  std::string packageName = GetAndroidPackageName();
//  if (packageName.empty()) {
//    return "./";
//  }
//  return "/data/data/" + packageName + '/';
//}

}  // namespace lite
}  // namespace mindspore
