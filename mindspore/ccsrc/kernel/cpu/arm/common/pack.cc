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

#include "kernel/cpu/arm/common/pack.h"

namespace mindspore::kernel {
Packed::~Packed() {
  if (data_ != nullptr) {
    free(data_);
    data_ = nullptr;
  }
  delete[] shape_;
  shape_ = nullptr;
  delete[] stride_;
  stride_ = nullptr;
}

#ifdef ENABLE_FP16
void Im2ColPackUnit(float16_t *input_data, ConvParameter *conv_param, float16_t *packed_input, int real_cal_num,
                    int block_index) {
  // input format : nhwc
  int kernel_h = conv_param->kernel_h_;
  int kernel_w = conv_param->kernel_w_;
  int stride_h = conv_param->stride_h_;
  int stride_w = conv_param->stride_w_;
  int pad_h = conv_param->pad_h_;
  int pad_w = conv_param->pad_w_;
  int dilation_h = conv_param->dilation_h_;
  int dilation_w = conv_param->dilation_w_;
  int in_channel = conv_param->input_channel_;
  int in_h = conv_param->input_h_;
  int in_w = conv_param->input_w_;
  int out_w = conv_param->output_w_;
  int channel_block = UP_DIV(in_channel, 8);
  int kernel_plane = kernel_h * kernel_w;

  for (int i = 0; i < real_cal_num; i++) {
    int block_start = block_index + i;
    int input_h = block_start / out_w * stride_h - pad_h;
    int input_w = block_start % out_w * stride_w - pad_w;
    for (int j = 0; j < kernel_h; j++) {
      int input_y = input_h + j * dilation_h;
      if (input_y < 0 || input_y >= in_h) {
        continue;
      }
      int input_y_stride = input_y * in_w * in_channel;
      for (int n = 0; n < kernel_w; n++) {
        int input_x = input_w + n * dilation_w;
        if (input_x < 0 || input_x >= in_w) {
          continue;
        }
        int input_x_stride = input_y_stride + input_x * in_channel;
        int input_plane_offset = (j * kernel_w + n) * real_cal_num * C8NUM;
        for (int m = 0; m < channel_block; m++) {
          int channel_block_stride = input_x_stride + m * C8NUM;
          int channel_block_offset = input_plane_offset + m * real_cal_num * C8NUM * kernel_plane;
          for (int z = 0; z < C8NUM; z++) {
            float *origin_data_ptr = input_data + channel_block_stride + z;
            float *packed_input_ptr = packed_input + channel_block_offset + z;
            *packed_input_ptr = *origin_data_ptr;
          }
        }  // channel_block loop
      }    // kernel_w loop
    }      // kernel_h loop
  }        // tile num loop
}

void PackWeight(float16_t *weight_data, ConvParameter *conv_param, Packed *packed_weight) {
  // original weight format : hwio
  int tile_num = 8;
  int inchannel_block = 8;
  int kernel_h = conv_param->kernel_h_;
  int kernel_w = conv_param->kernel_w_;
  int in_channel = conv_param->input_channel_;
  int out_channel = conv_param->output_channel_;
  int kernel_block = UP_DIV(out_channel, tile_num);
  int channel_block = UP_DIV(in_channel, inchannel_block);
  int kernel_plane = kernel_h * kernel_w;
  int pack_weight_size = kernel_block * channel_block * tile_num * inchannel_block * kernel_plane;
  packed_weight->data_size_ = pack_weight_size * sizeof(float16_t);
  packed_weight->data_ = malloc(pack_weight_size * sizeof(float16_t));
  memset(packed_weight->data_, 0, pack_weight_size * sizeof(float16_t));
  float16_t *packed_weight_data = (float16_t *)(packed_weight->data_);

  int unit_size = tile_num * inchannel_block;
  int block_size = pack_weight_size / kernel_block;

  for (int m = 0; m < kernel_plane; m++) {
    int kernel_plane_stride = m * out_channel * in_channel;
    int packed_kernel_plane_stride = m * unit_size;
    for (int i = 0; i < channel_block; i++) {
      int channel_block_stride = kernel_plane_stride + i * inchannel_block * out_channel;
      int packed_channel_block_size = packed_kernel_plane_stride + i * unit_size * kernel_plane;
      int ic_remainder = in_channel - i * channel_block * inchannel_block;
      int real_ic_num = ic_remainder < inchannel_block ? ic_remainder : inchannel_block;
      for (int h = 0; h < real_ic_num; h++) {
        int block_stride = channel_block_stride + h * out_channel;
        int packed_block_stride = packed_channel_block_size + h * tile_num;
        for (int j = 0; j < kernel_block; j++) {
          int kernel_block_stride = block_stride + j * tile_num;
          int packed_kernel_block_size = packed_block_stride + j * block_size;
          int oc_remainder = out_channel - j * kernel_block * tile_num;
          int real_oc_num = oc_remainder < tile_num ? oc_remainder : tile_num;
          for (int k = 0; k < real_oc_num; k++) {
            float16_t *origin_data_ptr = weight_data + kernel_block_stride + k;
            float16_t *packed_data_ptr = packed_weight_data + packed_kernel_block_size + k;
            *packed_data_ptr = *origin_data_ptr;
          }
        }  // kernel block loop
      }    // inchannel block loop
    }      // channel block loop
  }        // kernel plane loop
  packed_weight->packed_ = true;
}

void PackWeightToC8(const float16_t *origin_weight_data, float16_t *packed_weight_data, ConvParameter *conv_param) {
  // origin weight format : hwio
  int input_channel = conv_param->input_channel_;
  int ic8 = UP_DIV(input_channel, C8NUM);
  int output_channel = conv_param->output_channel_;
  int kernel_plane = conv_param->kernel_h_ * conv_param->kernel_w_;

  for (int k = 0; k < kernel_plane; k++) {
    int src_kernel_offset = k * output_channel * input_channel;
    int dst_kernel_offset = k * C8NUM;
    for (int o = 0; o < output_channel; o++) {
      int src_oc_offset = src_kernel_offset + o;
      int dst_oc_offset = dst_kernel_offset + o * ic8 * kernel_plane * C8NUM;
      for (int i = 0; i < input_channel; i++) {
        int c8_block_num = i / C8NUM;
        int c8_block_rem = i % C8NUM;
        int src_ic_offset = src_oc_offset + i * output_channel;
        int dst_ic_offset = dst_oc_offset + c8_block_num * kernel_plane * C8NUM + c8_block_rem;
        (packed_weight_data + dst_ic_offset)[0] = (origin_weight_data + src_ic_offset)[0];
      }
    }
  }
}

void Im2ColPack(float16_t *input_data, ConvParameter *conv_param, Packed *packed_input) {
  // input format : nhwc
  int kernel_h = conv_param->kernel_h_;
  int kernel_w = conv_param->kernel_w_;
  int stride_h = conv_param->stride_h_;
  int stride_w = conv_param->stride_w_;
  int pad_h = conv_param->pad_h_;
  int pad_w = conv_param->pad_w_;
  int dilation_h = conv_param->dilation_h_;
  int dilation_w = conv_param->dilation_w_;
  int in_channel = conv_param->input_channel_;
  int in_batch = conv_param->input_batch_;
  int in_h = conv_param->input_h_;
  int in_w = conv_param->input_w_;
  int out_h = conv_param->output_h_;
  int out_w = conv_param->output_w_;
  int out_plane = out_h * out_w;

  int tile_num = 16;
  int inchannel_block = 8;
  int channel_block = UP_DIV(in_channel, inchannel_block);
  int kernel_plane = kernel_h * kernel_w;
  int out_block = UP_DIV(out_plane, tile_num);
  int unit_size = kernel_plane * channel_block * inchannel_block;
  int packed_input_size = out_block * tile_num * unit_size;

  packed_input->data_size_ = packed_input_size * sizeof(float16_t);
  packed_input->data_ = malloc(packed_input_size * sizeof(float16_t));
  memset(packed_input->data_, 0, packed_input_size * sizeof(float16_t));
  float16_t *packed_input_data = (float16_t *)packed_input->data_;

  for (int b = 0; b < in_batch; b++) {
    for (int k = 0; k < out_block; k++) {
      int out_block_stride = k * unit_size * tile_num;
      int block_index = k * tile_num;
      for (int i = 0; i < tile_num; i++) {
        int block_start = block_index + i;
        if (block_start >= out_plane) {
          continue;
        }
        int tile_unit_offset = out_block_stride + i * inchannel_block;
        int input_h = block_start / out_w * stride_h - pad_h;
        int input_w = block_start % out_w * stride_w - pad_w;
        for (int j = 0; j < kernel_h; j++) {
          int input_y = input_h + j * dilation_h;
          if (input_y < 0 || input_y >= in_h) {
            continue;
          }
          int input_y_stride = input_y * in_w * in_channel;
          for (int n = 0; n < kernel_w; n++) {
            int input_x = input_w + n * dilation_w;
            if (input_x < 0 || input_x >= in_w) {
              continue;
            }
            int input_x_stride = input_y_stride + input_x * in_channel;
            int input_plane_offset = tile_unit_offset + (j * kernel_w + n) * tile_num * inchannel_block;
            for (int m = 0; m < channel_block; m++) {
              int channel_block_stride = input_x_stride + m * inchannel_block;
              int channel_block_offset = input_plane_offset + m * tile_num * inchannel_block * kernel_plane;
              for (int z = 0; z < inchannel_block; z++) {
                float16_t *origin_data_ptr = input_data + channel_block_stride + z;
                float16_t *packed_input_ptr = packed_input_data + channel_block_offset + z;
                *packed_input_ptr = *origin_data_ptr;
              }
            }  // channel_block loop
          }    // kernel_w loop
        }      // kernel_h loop
      }        // tile num loop
    }          // out block loop
  }            // input batch loop
  packed_input->packed_ = true;
}
#endif

void PackWeight(float *weight_data, ConvParameter *conv_param, Packed *packed_weight) {
  // original weight format : hwio
  int tile_num = 8;
  int inchannel_block = 4;
  int kernel_h = conv_param->kernel_h_;
  int kernel_w = conv_param->kernel_w_;
  int in_channel = conv_param->input_channel_;
  int out_channel = conv_param->output_channel_;
  int kernel_block = UP_DIV(out_channel, tile_num);
  int channel_block = UP_DIV(in_channel, inchannel_block);
  int kernel_plane = kernel_h * kernel_w;
  int pack_weight_size = kernel_block * channel_block * tile_num * inchannel_block * kernel_plane;
  packed_weight->data_size_ = pack_weight_size * sizeof(float);
  packed_weight->data_ = malloc(pack_weight_size * sizeof(float));
  memset(packed_weight->data_, 0, pack_weight_size);
  float *packed_weight_data = (float *)(packed_weight->data_);

  int unit_size = tile_num * inchannel_block;
  int block_size = pack_weight_size / kernel_block;

  for (int m = 0; m < kernel_plane; m++) {
    int kernel_plane_stride = m * out_channel * in_channel;
    int packed_kernel_plane_stride = m * unit_size * channel_block;
    for (int i = 0; i < channel_block; i++) {
      int channel_block_stride = kernel_plane_stride + i * inchannel_block * out_channel;
      int packed_channel_block_size = packed_kernel_plane_stride + i * unit_size;
      int ic_remainder = in_channel - i * channel_block * inchannel_block;
      int real_ic_num = ic_remainder < inchannel_block ? ic_remainder : inchannel_block;
      for (int h = 0; h < real_ic_num; h++) {
        int block_stride = channel_block_stride + h * out_channel;
        int packed_block_stride = packed_channel_block_size + h * tile_num;
        for (int j = 0; j < kernel_block; j++) {
          int kernel_block_stride = block_stride + j * tile_num;
          int packed_kernel_block_size = packed_block_stride + j * block_size;
          int oc_remainder = out_channel - j * kernel_block * tile_num;
          int real_oc_num = oc_remainder < tile_num ? oc_remainder : tile_num;
          for (int k = 0; k < real_oc_num; k++) {
            float *origin_data_ptr = weight_data + kernel_block_stride + k;
            float *packed_data_ptr = packed_weight_data + packed_kernel_block_size + k;
            *packed_data_ptr = *origin_data_ptr;
          }
        }  // kernel block loop
      }    // inchannel block loop
    }      // channel block loop
  }        // kernel plane loop
  packed_weight->packed_ = true;
}

void PackWeight(uint8_t *weight_data, ConvParameter *conv_param, Packed *packed_weight) {
  // todo
  // original weight format : hwio
  int tile_num = 4;
  int inchannel_block = 4;
  int kernel_h = conv_param->kernel_h_;
  int kernel_w = conv_param->kernel_w_;
  int in_channel = conv_param->input_channel_;
  int out_channel = conv_param->output_channel_;
  int kernel_block = UP_DIV(out_channel, tile_num);
  int channel_block = UP_DIV(in_channel, BLOCK);
  int kernel_plane = kernel_h * kernel_w;
  int kernel_size = kernel_plane * in_channel * out_channel;
  int pack_weight_size = kernel_block * channel_block * tile_num * inchannel_block * kernel_plane;
  packed_weight->data_size_ = pack_weight_size * sizeof(uint8_t);
  packed_weight->data_ = malloc(pack_weight_size * sizeof(uint8_t));
  uint8_t *packed_weight_data = (uint8_t *)(packed_weight->data_);

  uint8_t *reset_weight_data = (uint8_t *)(malloc(pack_weight_size * sizeof(uint8_t)));
  memset(reset_weight_data, 0, pack_weight_size * sizeof(uint8_t));
  memcpy(reset_weight_data, weight_data, kernel_size * sizeof(uint8_t));

  int unit_size = tile_num * inchannel_block;
  int block_size = pack_weight_size / kernel_block;

  for (int m = 0; m < kernel_plane; m++) {
    int kernel_plane_stride = m * out_channel * in_channel;
    int packed_kernel_plane_stride = m * unit_size * channel_block;
    for (int i = 0; i < channel_block; i++) {
      int channel_block_stride = kernel_plane_stride + i * inchannel_block * out_channel;
      int packed_channel_block_size = packed_kernel_plane_stride + i * unit_size;
      for (int j = 0; j < kernel_block; j++) {
        int kernel_block_stride = channel_block_stride + j * tile_num;
        int packed_kernel_block_size = packed_channel_block_size + j * block_size;
        for (int k = 0; k < tile_num; k++) {
          int block_stride = kernel_block_stride + k;
          int packed_block_stride = packed_kernel_block_size + k * inchannel_block;
          for (int h = 0; h < inchannel_block; h++) {
            uint8_t *origin_data_ptr = reset_weight_data + block_stride + h * out_channel;
            uint8_t *packed_data_ptr = packed_weight_data + packed_block_stride + h;
            *packed_data_ptr = *origin_data_ptr;
          }
        }  // tile num loop
      }    // kernel block loop
    }      // channel block loop
  }        // kernel plane loop
  packed_weight->packed_ = true;
  free(reset_weight_data);
}

void Im2ColPackUnit(float *input_data, ConvParameter *conv_param, float *packed_input, int real_cal_num,
                    int block_index) {
  // input format : nhwc
  int kernel_h = conv_param->kernel_h_;
  int kernel_w = conv_param->kernel_w_;
  int stride_h = conv_param->stride_h_;
  int stride_w = conv_param->stride_w_;
  int pad_h = conv_param->pad_h_;
  int pad_w = conv_param->pad_w_;
  int dilation_h = conv_param->dilation_h_;
  int dilation_w = conv_param->dilation_w_;
  int in_channel = conv_param->input_channel_;
  int in_h = conv_param->input_h_;
  int in_w = conv_param->input_w_;
  int out_w = conv_param->output_w_;
  int channel_block = UP_DIV(in_channel, 4);

  for (int i = 0; i < real_cal_num; i++) {
    int block_start = block_index + i;
    int input_h = block_start / out_w * stride_h - pad_h;
    int input_w = block_start % out_w * stride_w - pad_w;
    for (int j = 0; j < kernel_h; j++) {
      int input_y = input_h + j * dilation_h;
      if (input_y < 0 || input_y >= in_h) {
        continue;
      }
      int input_y_stride = input_y * in_w * in_channel;
      for (int n = 0; n < kernel_w; n++) {
        int input_x = input_w + n * dilation_w;
        if (input_x < 0 || input_x >= in_w) {
          continue;
        }
        int input_x_stride = input_y_stride + input_x * in_channel;
        int input_plane_offset = (j * kernel_w + n) * C8NUM * C4NUM * channel_block + i * C4NUM * channel_block;
        for (int m = 0; m < channel_block; m++) {
          int channel_block_stride = input_x_stride + m * C4NUM;
          int channel_block_offset = input_plane_offset + m * C8NUM * C4NUM;
          int in_channel_remainder = in_channel - m * C4NUM;
          in_channel_remainder = in_channel_remainder < C4NUM ? in_channel_remainder : C4NUM;
          for (int z = 0; z < in_channel_remainder; z++) {
            float *origin_data_ptr = input_data + channel_block_stride + z;
            float *packed_input_ptr = packed_input + channel_block_offset + z;
            *packed_input_ptr = *origin_data_ptr;
          }
        }  // channel_block loop
      }    // kernel_w loop
    }      // kernel_h loop
  }        // tile num loop
}

void Im2ColPack(float *input_data, ConvParameter *conv_param, Packed *packed_input) {
  // input format : nhwc
  int kernel_h = conv_param->kernel_h_;
  int kernel_w = conv_param->kernel_w_;
  int stride_h = conv_param->stride_h_;
  int stride_w = conv_param->stride_w_;
  int pad_h = conv_param->pad_h_;
  int pad_w = conv_param->pad_w_;
  int dilation_h = conv_param->dilation_h_;
  int dilation_w = conv_param->dilation_w_;
  int in_channel = conv_param->input_channel_;
  int in_batch = conv_param->input_batch_;
  int in_h = conv_param->input_h_;
  int in_w = conv_param->input_w_;
  int out_h = conv_param->output_h_;
  int out_w = conv_param->output_w_;
  int out_plane = out_h * out_w;

  int tile_num = 8;
  int inchannel_block = 4;
  int channel_block = UP_DIV(in_channel, inchannel_block);
  int kernel_plane = kernel_h * kernel_w;
  int out_block = UP_DIV(out_plane, tile_num);
  int unit_size = kernel_plane * channel_block * inchannel_block;
  int packed_input_size = out_block * tile_num * unit_size;

  packed_input->data_size_ = packed_input_size * sizeof(float);
  packed_input->data_ = malloc(packed_input_size * sizeof(float));
  memset(packed_input->data_, 0, packed_input_size * sizeof(float));
  float *packed_input_data = (float *)packed_input->data_;

  for (int b = 0; b < in_batch; b++) {
    for (int k = 0; k < out_block; k++) {
      int out_block_stride = k * unit_size * tile_num;
      int block_index = k * tile_num;
      for (int i = 0; i < tile_num; i++) {
        int block_start = block_index + i;
        if (block_start >= out_plane) {
          continue;
        }
        int tile_unit_offset = out_block_stride + i * inchannel_block;
        int input_h = block_start / out_w * stride_h - pad_h;
        int input_w = block_start % out_w * stride_w - pad_w;
        for (int j = 0; j < kernel_h; j++) {
          int input_y = input_h + j * dilation_h;
          if (input_y < 0 || input_y >= in_h) {
            continue;
          }
          int input_y_stride = input_y * in_w * in_channel;
          for (int n = 0; n < kernel_w; n++) {
            int input_x = input_w + n * dilation_w;
            if (input_x < 0 || input_x >= in_w) {
              continue;
            }
            int input_x_stride = input_y_stride + input_x * in_channel;
            int input_plane_offset = tile_unit_offset + (j * kernel_w + n) * tile_num * inchannel_block * channel_block;
            for (int m = 0; m < channel_block; m++) {
              int channel_block_stride = input_x_stride + m * inchannel_block;
              int channel_block_offset = input_plane_offset + m * tile_num * inchannel_block;
              for (int z = 0; z < inchannel_block; z++) {
                float *origin_data_ptr = input_data + channel_block_stride + z;
                float *packed_input_ptr = packed_input_data + channel_block_offset + z;
                *packed_input_ptr = *origin_data_ptr;
              }
            }  // channel_block loop
          }    // kernel_w loop
        }      // kernel_h loop
      }        // tile num loop
    }          // out block loop
  }            // input batch loop
  packed_input->packed_ = true;
}

void Im2ColPackUnit(uint8_t *input_data, ConvParameter *conv_param, uint8_t *packed_input, int real_cal_num,
                    int block_index) {
  // todo
  // input format : nhwc
  int kernel_h = conv_param->kernel_h_;
  int kernel_w = conv_param->kernel_w_;
  int stride_h = conv_param->stride_h_;
  int stride_w = conv_param->stride_w_;
  int pad_h = conv_param->pad_h_;
  int pad_w = conv_param->pad_w_;
  int dilation_h = conv_param->dilation_h_;
  int dilation_w = conv_param->dilation_w_;
  int in_channel = conv_param->input_channel_;
  int in_h = conv_param->input_h_;
  int in_w = conv_param->input_w_;
  int out_w = conv_param->output_w_;
  int channel_block = UP_DIV(in_channel, 4);

  for (int i = 0; i < real_cal_num; i++) {
    int block_start = block_index + i;
    int input_h = block_start / out_w * stride_h - pad_h;
    int input_w = block_start % out_w * stride_w - pad_w;
    for (int j = 0; j < kernel_h; j++) {
      int input_y = input_h + j * dilation_h;
      if (input_y < 0 || input_y >= in_h) {
        continue;
      }
      int input_y_stride = input_y * in_w * in_channel;
      for (int n = 0; n < kernel_w; n++) {
        int input_x = input_w + n * dilation_w;
        if (input_x < 0 || input_x >= in_w) {
          continue;
        }
        int input_x_stride = input_y_stride + input_x * in_channel;
        int input_plane_offset = (j * kernel_w + n) * real_cal_num * C4NUM * channel_block;
        for (int m = 0; m < channel_block; m++) {
          int channel_block_stride = input_x_stride + m * C4NUM;
          int channel_block_offset = input_plane_offset + m * real_cal_num * C4NUM;
          for (int z = 0; z < C4NUM; z++) {
            uint8_t *origin_data_ptr = input_data + channel_block_stride + z;
            uint8_t *packed_input_ptr = packed_input + channel_block_offset + z;
            *packed_input_ptr = *origin_data_ptr;
          }
        }  // channel_block loop
      }    // kernel_w loop
    }      // kernel_h loop
  }        // tile num loop
}

void Im2ColPack(uint8_t *input_data, ConvParameter *conv_param, Packed *packed_input) {
  // input format : nhwc
  int kernel_h = conv_param->kernel_h_;
  int kernel_w = conv_param->kernel_w_;
  int stride_h = conv_param->stride_h_;
  int stride_w = conv_param->stride_w_;
  int pad_h = conv_param->pad_h_;
  int pad_w = conv_param->pad_w_;
  int dilation_h = conv_param->dilation_h_;
  int dilation_w = conv_param->dilation_w_;
  int in_batch = conv_param->input_batch_;
  int in_channel = conv_param->input_channel_;
  int in_h = conv_param->input_h_;
  int in_w = conv_param->input_w_;
  int out_h = conv_param->output_h_;
  int out_w = conv_param->output_w_;
  int out_plane = out_h * out_w;

  int tile_num = 4;
  int inchannel_block = 4;
  int channel_block = UP_DIV(in_channel, BLOCK);
  int kernel_plane = kernel_h * kernel_w;
  int unit_size = kernel_plane * channel_block * inchannel_block;
  int out_block = UP_DIV(out_plane, tile_num);
  int packed_input_size = out_block * tile_num * unit_size;

  packed_input->data_size_ = packed_input_size * sizeof(uint8_t);
  packed_input->data_ = malloc(packed_input_size * sizeof(uint8_t));
  memset(packed_input->data_, 0, packed_input_size * sizeof(uint8_t));
  uint8_t *packed_input_data = (uint8_t *)packed_input->data_;

  for (int b = 0; b < in_batch; b++) {
    for (int k = 0; k < out_block; k++) {
      int out_block_stride = k * unit_size * tile_num;
      int block_index = k * tile_num;
      for (int i = 0; i < tile_num; i++) {
        int block_start = block_index + i;
        if (block_start >= out_plane) {
          continue;
        }
        int tile_unit_offset = out_block_stride + i * inchannel_block;
        int input_h = block_start / out_w * stride_h - pad_h;
        int input_w = block_start % out_w * stride_w - pad_w;
        for (int j = 0; j < kernel_h; j++) {
          int input_y = input_h + j * dilation_h;
          if (input_y < 0 || input_y >= in_h) {
            continue;
          }
          int input_y_stride = input_y * in_w * in_channel;
          for (int n = 0; n < kernel_w; n++) {
            int input_x = input_w + n * dilation_w;
            if (input_x < 0 || input_x >= in_w) {
              continue;
            }
            int input_x_stride = input_y_stride + input_x * in_channel;
            int input_plane_offset = tile_unit_offset + (j * kernel_w + n) * tile_num * inchannel_block * channel_block;
            for (int m = 0; m < channel_block; m++) {
              int channel_block_stride = input_x_stride + m * inchannel_block;
              int channel_block_offset = input_plane_offset + m * tile_num * inchannel_block;
              for (int z = 0; z < inchannel_block; z++) {
                uint8_t *origin_data_ptr = input_data + channel_block_stride + z;
                uint8_t *packed_input_ptr = packed_input_data + channel_block_offset + z;
                *packed_input_ptr = *origin_data_ptr;
              }
            }  // channel block loop
          }    // kernel_w loop
        }      // kernel_h loop
      }        // tile num loop
    }          // out block loop
  }            // input batch loop
  packed_input->packed_ = true;
}

void PackWeightToC8(const uint8_t *origin_weight_data, int16_t *packed_weight_data, ConvParameter *conv_param) {
  // origin weight format : hwio
  int input_channel = conv_param->input_channel_;
  int ic8 = UP_DIV(input_channel, C8NUM);
  int output_channel = conv_param->output_channel_;
  int filter_zp = conv_param->quant_arg_->weight_zero_point_[0];
  int kernel_plane = conv_param->kernel_h_ * conv_param->kernel_w_;

  for (int k = 0; k < kernel_plane; k++) {
    int src_kernel_offset = k * output_channel * input_channel;
    int dst_kernel_offset = k * C8NUM;
    for (int o = 0; o < output_channel; o++) {
      int src_oc_offset = src_kernel_offset + o;
      int dst_oc_offset = dst_kernel_offset + o * ic8 * kernel_plane * C8NUM;
      for (int i = 0; i < input_channel; i++) {
        int c8_block_num = i / C8NUM;
        int c8_block_rem = i % C8NUM;
        int src_ic_offset = src_oc_offset + i * output_channel;
        int dst_ic_offset = dst_oc_offset + c8_block_num * kernel_plane * C8NUM + c8_block_rem;
        (packed_weight_data + dst_ic_offset)[0] = (int16_t)((origin_weight_data + src_ic_offset)[0] - filter_zp);
      }
    }
  }
}

void PackWeightToC4(const float *origin_weight_data, float *packed_weight_data, ConvParameter *conv_param) {
  // origin weight format : hwio
  int input_channel = conv_param->input_channel_;
  int ic4 = UP_DIV(input_channel, C4NUM);
  int output_channel = conv_param->output_channel_;
  int kernel_plane = conv_param->kernel_h_ * conv_param->kernel_w_;

  for (int k = 0; k < kernel_plane; k++) {
    int src_kernel_offset = k * output_channel * input_channel;
    int dst_kernel_offset = k * C4NUM;
    for (int o = 0; o < output_channel; o++) {
      int src_oc_offset = src_kernel_offset + o;
      int dst_oc_offset = dst_kernel_offset + o * kernel_plane * ic4 * C4NUM;
      for (int i = 0; i < input_channel; i++) {
        int c4_block_num = i / C4NUM;
        int c4_block_rem = i % C4NUM;
        int src_ic_offset = src_oc_offset + i * output_channel;
        int dst_ic_offset = dst_oc_offset + c4_block_num * kernel_plane * C4NUM + c4_block_rem;
        (packed_weight_data + dst_ic_offset)[0] = (origin_weight_data + src_ic_offset)[0];
      }
    }
  }
}
}  // namespace mindspore::kernel