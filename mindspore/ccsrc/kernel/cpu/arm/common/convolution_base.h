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

#ifndef MINDSPORE_CCSRC_KERNEL_ARMCPU_CONVOLUTION_BASE_H_
#define MINDSPORE_CCSRC_KERNEL_ARMCPU_CONVOLUTION_BASE_H_

#include <vector>
#include <string>
#include <limits>
#ifdef MS_USE_NEON
#include <arm_neon.h>
#endif
#include "ir/anf.h"
#include "session/anf_runtime_algorithm.h"

namespace mindspore::kernel {
#define UP_DIV(x, y) (((x) + (y) - (1)) / (y))
#define BLOCK 4
#define TILE_NUM 8

struct ConvParameter {
  int kernel_h_;
  int kernel_w_;
  int stride_h_;
  int stride_w_;
  int dilation_h_;
  int dilation_w_;
  int pad_h_;
  int pad_w_;
  int n_dim_;
  std::string pad_mode_;
  int input_batch_;
  int input_h_;
  int input_w_;
  int input_channel_;
  int output_batch_;
  int output_h_;
  int output_w_;
  int output_channel_;
  float fp_out_act_min_;
  float fp_out_act_max_;
  std::vector<int> input_zero_point_;  // store per layer or per channel value
  std::vector<double> input_scale_;
  std::vector<int> weight_zero_point_;
  std::vector<double> weight_scale_;
  std::vector<int> output_zero_point_;
  std::vector<double> output_scale_;
  int32_t out_act_min_;
  int32_t out_act_max_;
};

struct Im2ColParameter {
  int kernel_h_;
  int kernel_w_;
  int stride_h_;
  int stride_w_;
  int dilation_h_;
  int dilation_w_;
  int pad_h_;
  int pad_w_;
  int input_h_;
  int input_w_;
  int input_channel_;
  int output_h_;
  int output_w_;
  int output_channel_;
};

struct Packed {
  bool packed_{};
  void *data_{};
  int n_dim_{};
  int *stride_{};
  int *shape_{};
  int data_size_{};
  // data type
  ~Packed();
};

void InitIm2ColParam(const ConvParameter *conv_param, Im2ColParameter *im2col_param) {
  im2col_param->kernel_h_ = conv_param->kernel_h_;
  im2col_param->kernel_w_ = conv_param->kernel_w_;
  im2col_param->pad_h_ = conv_param->pad_h_;
  im2col_param->pad_w_ = conv_param->pad_w_;
  im2col_param->dilation_h_ = conv_param->dilation_h_;
  im2col_param->dilation_w_ = conv_param->dilation_w_;
  im2col_param->stride_h_ = conv_param->stride_h_;
  im2col_param->stride_w_ = conv_param->stride_w_;
  im2col_param->input_channel_ = conv_param->input_channel_;
  im2col_param->input_h_ = conv_param->input_h_;
  im2col_param->input_w_ = conv_param->input_w_;
  im2col_param->output_channel_ = conv_param->output_channel_;
  im2col_param->output_h_ = conv_param->output_h_;
  im2col_param->output_w_ = conv_param->output_w_;
}

void InitConvParam(const CNodePtr &kernel_node, ConvParameter *conv_param) {
  // assume format NHWC
  MS_EXCEPTION_IF_NULL(kernel_node);
  std::vector<size_t> src_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  conv_param->input_batch_ = src_shape[0];
  conv_param->input_h_ = src_shape[1];
  conv_param->input_w_ = src_shape[2];
  conv_param->input_channel_ = src_shape[3];
  std::vector<size_t> dst_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
  conv_param->output_batch_ = dst_shape[0];
  conv_param->output_h_ = dst_shape[1];
  conv_param->output_w_ = dst_shape[2];
  conv_param->output_channel_ = dst_shape[3];

  std::vector<size_t> weight_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  conv_param->kernel_h_ = weight_shape[1];
  conv_param->kernel_w_ = weight_shape[2];
  auto stride = AnfAlgo::GetNodeAttr<std::vector<int>>(kernel_node, "stride");
  conv_param->stride_h_ = stride[1];
  conv_param->stride_w_ = stride[2];
  auto dilation = AnfAlgo::GetNodeAttr<std::vector<int>>(kernel_node, "dilation");
  conv_param->dilation_h_ = dilation[1];
  conv_param->dilation_w_ = dilation[2];
  auto pad = AnfAlgo::GetNodeAttr<std::vector<int>>(kernel_node, "pad");
  conv_param->pad_h_ = pad[1];
  conv_param->pad_w_ = pad[2];

  conv_param->pad_mode_ = AnfAlgo::GetNodeAttr<std::string>(kernel_node, "pad_mode");
  if (conv_param->pad_mode_ == "") {
    conv_param->pad_h_ = ((conv_param->output_h_ - 1) * conv_param->stride_h_ +
                          (conv_param->kernel_h_ - 1) * conv_param->dilation_h_ + 1 - conv_param->input_h_) /
                         2;
    conv_param->pad_w_ = ((conv_param->output_w_ - 1) * conv_param->stride_w_ +
                          (conv_param->kernel_w_ - 1) * conv_param->dilation_w_ + 1 - conv_param->input_w_) /
                         2;
  }
  // set quant param if data type is uint8
}

template <typename T>
void Im2ColPack(T *input_data, Im2ColParameter *im2col_param, Packed *packed_input) {
  // input format : nhwc
  auto kernel_h = im2col_param->kernel_h_;
  auto kernel_w = im2col_param->kernel_w_;
  auto stride_h = im2col_param->stride_h_;
  auto stride_w = im2col_param->stride_w_;
  auto pad_h = im2col_param->pad_h_;
  auto pad_w = im2col_param->pad_w_;
  auto dilation_h = im2col_param->dilation_h_;
  auto dilation_w = im2col_param->dilation_w_;
  auto in_channel = im2col_param->input_channel_;
  auto in_w = im2col_param->input_w_;
  auto out_h = im2col_param->output_h_;
  auto out_w = im2col_param->output_w_;
  int out_plane = out_h * out_w;

  int tile_num, inchannel_block;
  if (std::is_same<T, float>::value) {
    tile_num = 8;
    inchannel_block = 4;
  } else if (std::is_same<T, uint8_t>::value) {
    tile_num = 4;
    inchannel_block = 16;
  } else {
    MS_EXCEPTION(ValueError) << "Unsupported data type.";
  }

  int channel_block = UP_DIV(in_channel, inchannel_block);
  int kernel_plane = kernel_h * kernel_w;

  int unit_size = kernel_plane * channel_block * inchannel_block;
  int packed_input_size = out_plane * unit_size;
  packed_input->data_ = malloc(packed_input_size * sizeof(T));
  memset(packed_input->data_, 0, packed_input_size * sizeof(T));
  T *packed_input_data = static_cast<T *>(packed_input->data_);

  int out_block = UP_DIV(out_plane, tile_num);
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
        auto input_y = input_h + j * dilation_h;
        if (input_y < 0 || input_y >= input_h) {
          continue;
        }
        int input_y_stride = input_y * in_w * in_channel;
        for (int n = 0; n < kernel_w; n++) {
          auto input_x = input_w + n * dilation_w;
          if (input_x < 0 || input_x >= input_w) {
            continue;
          }
          int input_x_stride = input_y_stride + input_x * in_channel;
          int input_plane_offset = tile_unit_offset + (j * kernel_w + n) * tile_num * inchannel_block * channel_block;
          for (int m = 0; m < channel_block; m++) {
            int channel_block_stride = input_x_stride + m * inchannel_block;
            int channel_block_offset = input_plane_offset + m * tile_num * inchannel_block;
            for (int z = 0; z < inchannel_block; z++) {
              T *origin_data_ptr = input_data + channel_block_stride + z;
              T *packed_input_ptr = packed_input_data + channel_block_offset + z;
              *packed_input_ptr = *origin_data_ptr;
            }
          }
        }
      }
    }
  }
  packed_input->packed_ = true;
}

template <typename T>
void PackWeight(T *weight_data, ConvParameter *conv_param, Packed *packed_weight) {
  // original weight format : hwio
  int tile_num, inchannel_block;
  if (std::is_same<T, float>::value) {
    tile_num = 8;
    inchannel_block = 4;
  } else if (std::is_same<T, uint8_t>::value) {
    tile_num = 4;
    inchannel_block = 16;
  } else {
    MS_EXCEPTION(ValueError) << "Unsupported data type.";
  }

  auto kernel_h = conv_param->kernel_h_;
  auto kernel_w = conv_param->kernel_w_;
  auto in_channel = conv_param->input_channel_;
  auto out_channel = conv_param->output_channel_;
  int kernel_block = UP_DIV(out_channel, tile_num);
  int channel_block = UP_DIV(in_channel, inchannel_block);
  int kernel_plane = kernel_h * kernel_w;
  int kernel_size = kernel_plane * in_channel * out_channel;
  int pack_weight_size = kernel_block * channel_block * tile_num * inchannel_block * kernel_plane;

  packed_weight->data_ = malloc(pack_weight_size * sizeof(T));
  T *packed_weight_data = reinterpret_cast<T *>(packed_weight->data_);

  T *reset_weight_data = reinterpret_cast<T *>(malloc(pack_weight_size * sizeof(T)));
  memset(reset_weight_data, 0, pack_weight_size * sizeof(T));
  memcpy(reset_weight_data, weight_data, kernel_size * sizeof(T));

  int unit_size = tile_num * inchannel_block;
  int block_size = pack_weight_size / kernel_block;

  for (int m = 0; m < kernel_plane; m++) {
    int kernel_plane_stride = m * out_channel * in_channel;
    int packed_kernel_plane_stride = m * unit_size * channel_block;
    for (int i = 0; i < channel_block; i++) {
      int channel_block_stride = kernel_plane_stride + i * inchannel_block * out_channel;
      int packed_channel_block_size = packed_kernel_plane_stride + i * unit_size;
      for (int h = 0; h < inchannel_block; h++) {
        int block_stride = channel_block_stride + h * out_channel;
        int packed_block_stride = packed_channel_block_size + h * tile_num;
        for (int j = 0; j < kernel_block; j++) {
          int kernel_block_stride = block_stride + j * tile_num;
          int packed_kernel_block_size = packed_block_stride + j * block_size;
          for (int k = 0; k < tile_num; k++) {
            auto origin_data_ptr = reset_weight_data + kernel_block_stride + k;
            auto packed_data_ptr = packed_weight_data + packed_kernel_block_size + k;
            *packed_data_ptr = *origin_data_ptr;
          }
        }
      }
    }
  }
  packed_weight->packed_ = true;
  free(reset_weight_data);
}

void Gemm(const Packed *packed_input, const Packed *packed_weight, float *output_data, ConvParameter *conv_param,
          const float *bias_data){};

void Gemm(const Packed *packed_input, const Packed *packed_weight, uint8_t *output_data, ConvParameter *conv_param,
          const int32_t *bias_data){};

void Gemm(const float *input_data, const float *weight_data, float *output_data, ConvParameter *conv_param,
          const float *bias_data){};

template <typename T>
void CalculateOutActivationRange(T &out_min, T &out_max, ConvParameter *conv_param) {
  auto minimum = std::numeric_limits<T>::min();
  auto maximum = std::numeric_limits<T>::max();
  if (std::is_same<T, float>::value) {
    conv_param->fp_out_act_min_ = minimum;
    conv_param->fp_out_act_max_ = maximum;
  } else if (std::is_same<T, uint8_t>::value) {
    conv_param->out_act_min_ = minimum;
    conv_param->out_act_max_ = maximum;
  } else {
    MS_EXCEPTION(ValueError) << "Unsupported data type.";
  }
}

void ConvPostFunc(const float *src_data, const float *bias_data, int out_channel) {}
}  // namespace mindspore::kernel

#endif  // MINDSPORE_CCSRC_KERNEL_ARMCPU_CONVOLUTION_BASE_H_
