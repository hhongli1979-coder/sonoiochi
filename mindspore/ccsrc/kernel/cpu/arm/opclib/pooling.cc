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

#include "kernel/cpu/arm/opclib/opclib.h"

namespace mindspore::kernel {
void AvgPooling(float *input_ptr, float *output_ptr, size_t data_size, PoolingParameter *pooling_param) {}

void MaxPooling(float *input_ptr, float *output_ptr, size_t data_size, PoolingParameter *pooling_param) {
  int stride_w = pooling_param->stride_w_;
  int stride_h = pooling_param->stride_h_;
  int pad_w = pooling_param->pad_l_;
  int pad_h = pooling_param->pad_u_;
  int win_w = pooling_param->window_w_;
  int win_h = pooling_param->window_h_;
  int in_channel = pooling_param->input_channel_;
  int in_batch = pooling_param->input_batch_;
  int in_w = pooling_param->input_w_;
  int in_h = pooling_param->input_h_;
  int output_w = pooling_param->output_w_;
  int output_h = pooling_param->output_h_;
  int output_channel = pooling_param->output_channel_;
  int output_batch = pooling_param->output_batch_;
  int out_plane = output_w * output_h;

  for (int i = 0; i < out_plane; i++) {
    int out_w_index = i % output_w;
    int out_h_index = i / output_w;
    int in_w_index = out_w_index * stride_w - pad_w;
    int in_h_index = out_h_index * stride_h - pad_h;
    int out_plane_offset = i * output_channel;
    for (int j = 0; j < in_channel; j++) {
      int in_channel_offset = j;
      float tmp_max = 0;
      for (int h = 0; h < win_h; h++) {
        for (int w = 0; w < win_w; w++) {
          if ((in_h_index + h) < 0 || (in_h_index + h) >= in_h || (in_w_index + w) < 0 || (in_w_index + w) >= in_w) {
            continue;
          } else {

          }
        }
      }
    }
  }
}
}  // namespace mindspore::kernel