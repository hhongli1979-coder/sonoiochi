/**
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/gpu/kernel/nn/conv2d_common_utils.h"

namespace mindspore {
namespace kernel {
template <typename T>
static string ArrayToStr(const T *array, int array_len = kDimSize) {
  std::string str;
  for (int i = 0; i < array_len; i++) {
    str += std::to_string(*(array + 1));
  }
  return str;
}

static std::ostream &operator<<(std::ostream &stream, const Conv2DParamsKey &conv2d_params_key) {
  stream << "Conv2DParamsKey \n"
         << "group = " << conv2d_params_key.cudnn_data_type << "\n"
         << "data_format = " << ArrayToStr<char>(conv2d_params_key.data_format) << "\n"
         << "input_shape = " << ArrayToStr<int64_t>(conv2d_params_key.input_shape) << "\n"
         << "filter_shape = " << ArrayToStr<int64_t>(conv2d_params_key.filter_shape) << "\n"
         << "output_shape = " << ArrayToStr<int64_t>(conv2d_params_key.output_shape) << "\n"
         << "pad_mode = " << ArrayToStr<char>(conv2d_params_key.pad_mode) << "\n"
         << "pad_list = " << ArrayToStr<int>(conv2d_params_key.pad_list) << "\n"
         << "stride = " << ArrayToStr<int>(conv2d_params_key.stride) << "\n"
         << "dilation = " << ArrayToStr<int>(conv2d_params_key.dilation) << "\n"
         << "group = " << conv2d_params_key.group << "\n";
  return stream;
}

void SetConv2DParamsKey(Conv2DParamsKey *conv2d_params_key, const int64_t &group,
                        const cudnnDataType_t &cudnn_data_type, const std::vector<int> &pad_list,
                        const std::vector<int> &stride, const std::vector<int> &dilation,
                        const std::vector<int64_t> &in_shape, const std::vector<int64_t> &output_shape,
                        const std::vector<int64_t> &filter_shape, const string &data_format, const string &pad_mode) {
  MS_EXCEPTION_IF_NULL(conv2d_params_key);
  memset(conv2d_params_key, 0, sizeof(Conv2DParamsKey));
  conv2d_params_key->cudnn_data_type = cudnn_data_type;
  conv2d_params_key->group = group;
  std::copy(pad_list.begin(), pad_list.end(), conv2d_params_key->pad_list);
  std::copy(stride.begin(), stride.end(), conv2d_params_key->stride);
  std::copy(dilation.begin(), dilation.end(), conv2d_params_key->dilation);
  std::copy(in_shape.begin(), in_shape.end(), conv2d_params_key->input_shape);
  std::copy(filter_shape.begin(), filter_shape.end(), conv2d_params_key->filter_shape);
  std::copy(output_shape.begin(), output_shape.end(), conv2d_params_key->output_shape);
  std::copy(data_format.begin(), data_format.end(), conv2d_params_key->data_format);
  std::copy(pad_mode.begin(), pad_mode.end(), conv2d_params_key->pad_mode);
}
template <typename T>
void SetConv2DParamsValue(Conv2DParamsValue<T> *conv2d_params_value, const T &algo, const size_t &input_size,
                          const size_t &filter_size, const size_t &output_size, const size_t &workspace_size,
                          const size_t &padded_size) {
  conv2d_params_value->algo_ = algo;
  conv2d_params_value->workspace_size_ = workspace_size;
  conv2d_params_value->output_size_ = output_size;
  conv2d_params_value->input_size_ = input_size;
  conv2d_params_value->filter_size_ = filter_size;
  conv2d_params_value->padded_size_ = padded_size;
}

}  // namespace kernel
}  // namespace mindspore
