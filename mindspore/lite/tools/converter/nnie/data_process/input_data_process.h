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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_NNIE_INPUT_DATA_PROCESS_H
#define MINDSPORE_LITE_TOOLS_CONVERTER_NNIE_INPUT_DATA_PROCESS_H
#include <string>
#include <vector>

namespace mindspore {
namespace dataprocess {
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
extern "C" bool ImageInputsDataGenerate(std::vector<std::vector<std::vector<float>>> *batch_inputs,
                                        char *mean_real_path, int norm_type, const CaffeInputParameter &blob,
                                        int input_channel, char *image_list, char *rgb_order, char *wk_directory,
                                        const std::vector<int> &input_shape, float data_scale);

}  // namespace dataprocess
}  // namespace mindspore
#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_NNIE_INPUT_DATA_PROCESS_H
