/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_NNIE_NNIE_SEGDATA_GENERATE_H
#define MINDSPORE_LITE_TOOLS_CONVERTER_NNIE_NNIE_SEGDATA_GENERATE_H
#include <map>
#include <string>
#include <vector>
#include <fstream>
#include <iomanip>
#include "base/base.h"
#include "include/errorcode.h"
#include "common/utils.h"

using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::lite::STATUS;

namespace mindspore {
namespace opt {
enum NormType {
  NO_PREPRO = 0,
  MEAN_FILE = 1,
  CHANNEL_MEAN_VALUE = 2,
  DATA_SCALE = 3,
  MEAN_FILE_WITH_DATA_SCALE = 4,
  CHANNEL_MEAN_VALUE_WITH_DATA_SCALE = 5
};
enum ImageType { SVP_BLOB_TYPE_S32 = 0, SVP_BLOB_TYPE_U8 = 1, SVP_BLOB_TYPE_YUV420SP = 3, SVP_BLOB_TYPE_YUV422SP = 5 };
#define DATA_SCALE_DEFAULT (0.00390625)

struct CaffeInputParameter {
  void *data_ptr = nullptr;
  int64_t ele_size = 0;
  int32_t mean_w = 0;
  int32_t mean_h = 0;
  int32_t mean_c = 0;
  int32_t mean_n = 0;
};

template <typename T>
STATUS TransBinDataToTxt(const char *buf, const size_t size, const std::string &format,
                         const std::vector<int32_t> &shape, const std::string &custom_data_path, std::string name,
                         size_t tensor_idx) {
  size_t elem_count = size / sizeof(T);
  T *src_data = static_cast<T *>(static_cast<void *>(const_cast<char *>(buf)));
  T *tensor_data = new T[elem_count];
  if (tensor_data == nullptr) {
    MS_LOG(ERROR) << "malloc memory failed.";
    return RET_ERROR;
  }
  if (memcpy_s(tensor_data, size, src_data, size) != EOK) {
    delete[] tensor_data;
    MS_LOG(ERROR) << "copy data failed.";
    return RET_ERROR;
  }
  if (format == "NHWC" && shape.size() == nnie::kInputSizeFour &&
      nnie::NHWC2NCHW<T>(src_data, tensor_data, shape) != RET_OK) {
    delete[] tensor_data;
    MS_LOG(ERROR) << "Transpose nhwc2nchw failed.";
    return RET_ERROR;
  }
  std::string write_file = custom_data_path + "seg_data." + name + "." + std::to_string(tensor_idx) + ".txt";
  std::ofstream fout(write_file, std::ios::app);
  std::ostringstream out;
  out << std::setprecision(10) << static_cast<float>(tensor_data[0]);
  for (size_t index = 1; index < elem_count; index++) {
    out << " " << std::setprecision(10) << static_cast<float>(tensor_data[index]);
  }
  fout << out.str() << "\n";
  fout.close();
  delete[] tensor_data;
  return RET_OK;
}

STATUS GenerateCustomLayerOutputData(const api::FuncGraphPtr &func_graph, const std::string &wk_config,
                                     const std::map<std::string, std::vector<int>> &custom_names);

}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_NNIE_NNIE_SEGDATA_GENERATE_H
