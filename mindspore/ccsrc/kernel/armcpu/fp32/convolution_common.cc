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

#include "kernel/armcpu/fp32/convolution_common.h"
#include "common/utils.h"

namespace mindspore {
namespace kernel {
#define UP_DIV(x, y) (((x) + (y) - (1)) / (y))
#define TILE_NUM 8
#define BLOCK 4

void ConvolutionConmmonFp32ARMCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  InitConvParam(kernel_node, conv_param_);
}

inline void Im2ColPack(float *input_data, Im2ColParameter *im2col_param, Packed *packed_input) {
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

  int channel_block = UP_DIV(in_channel, BLOCK);
  int kernel_plane = kernel_h * kernel_w;

  int unit_size = kernel_plane * channel_block * BLOCK;
  int packed_input_size = out_plane * unit_size;
  packed_input->data = malloc(packed_input_size * sizeof(float));
  memset(packed_input->data, 0, packed_input_size * sizeof(float));
  auto packed_input_data = static_cast<float *>(packed_input->data);

  int out_block = UP_DIV(out_plane, TILE_NUM);
  for (int k = 0; k < out_block; k++) {
    int out_block_stride = k * unit_size * TILE_NUM;
    int block_index = k * TILE_NUM;
    for (int i = 0; i < TILE_NUM; i++) {
      int block_start = block_index + i;
      if (block_start >= out_plane) {
        continue;
      }
      int tile_unit_offset = out_block_stride + i * BLOCK;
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
          int input_plane_offset = tile_unit_offset + (j * kernel_w + n) * TILE_NUM * BLOCK * channel_block;
          for (int m = 0; m < channel_block; m++) {
            int channel_block_stride = input_x_stride + m * BLOCK;
            int channel_block_offset = input_plane_offset + m * TILE_NUM * BLOCK;
            for (int z = 0; z < BLOCK; z++) {
              auto origin_data_ptr = input_data + channel_block_stride + z;
              auto packed_input_ptr = packed_input_data + channel_block_offset + z;
              *packed_input_ptr = *origin_data_ptr;
            }
          }
        }
      }
    }
  }
  packed_input->packed = true;
}

inline void PackWeight(float *weight_data, ConvParameter *conv_param, Packed *packed_weight) {
  // original weight format : hwio
  auto kernel_h = conv_param->kernel_h_;
  auto kernel_w = conv_param->kernel_w_;
  auto in_channel = conv_param->input_channel_;
  auto out_channel = conv_param->output_channel_;
  int kernel_block = UP_DIV(out_channel, TILE_NUM);
  int channel_block = UP_DIV(in_channel, BLOCK);
  int kernel_plane = kernel_h * kernel_w;
  int kernel_size = kernel_plane * in_channel * out_channel;
  int pack_weight_size = kernel_block * channel_block * TILE_NUM * BLOCK * kernel_plane;

  packed_weight->data = malloc(pack_weight_size * sizeof(float));
  auto packed_weight_data = static_cast<float *>(packed_weight->data);

  auto reset_weight_data = static_cast<float *>(malloc(pack_weight_size * sizeof(float)));
  memset(reset_weight_data, 0, pack_weight_size * sizeof(float));
  memcpy(reset_weight_data, weight_data, kernel_size * sizeof(float));

  int unit_size = TILE_NUM * BLOCK;
  int block_size = pack_weight_size / kernel_block;

  // weight packed into 8*4 block
  for (int m = 0; m < kernel_plane; m++) {
    int kernel_plane_stride = m * out_channel * in_channel;
    int packed_kernel_plane_stride = m * unit_size * channel_block;
    for (int i = 0; i < channel_block; i++) {
      int channel_block_stride = kernel_plane_stride + i * BLOCK * out_channel;
      int packed_channel_block_size = packed_kernel_plane_stride + i * unit_size;
      for (int h = 0; h < BLOCK; h++) {
        int block_stride = channel_block_stride + h * out_channel;
        int packed_block_stride = packed_channel_block_size + h * TILE_NUM;
        for (int j = 0; j < kernel_block; j++) {
          int kernel_block_stride = block_stride + j * TILE_NUM;
          int packed_kernel_block_size = packed_block_stride + j * block_size;
          for (int k = 0; k < TILE_NUM; k++) {
            auto origin_data_ptr = reset_weight_data + kernel_block_stride + k;
            auto packed_data_ptr = packed_weight_data + packed_kernel_block_size + k;
            packed_data_ptr[0] = origin_data_ptr[0];
          }
        }
      }
    }
  }
  packed_weight->packed = true;
  free(reset_weight_data);
}

inline void Conv(float *input_data, float *weight_data, float *bias_data, float *output_data,
                 ConvParameter *conv_param) {
  // Implement convolution with NHWC format

  // prepare packed weight
  Packed *packed_weight;
  PackWeight(weight_data, conv_param, packed_weight);

  // Init im2col params
  Im2ColParameter *im2col_param;
  InitIm2ColParam(conv_param, im2col_param);

  // Do im2col with packing for input
  Packed *packed_input;
  Im2ColPack(input_data, im2col_param, packed_input);

  // Gemm part
}

bool ConvolutionConmmonFp32ARMCPUKernel::Launch(const std::vector<AddressPtr> &inputs,
                                                const std::vector<AddressPtr> &workspace,
                                                const std::vector<AddressPtr> &outputs) {
  auto input_addr = reinterpret_cast<float *>(inputs[0]->addr);
  auto weight_addr = reinterpret_cast<float *>(inputs[1]->addr);
  float *bias_addr;
  if (inputs.size() == 3) {
    bias_addr = reinterpret_cast<float *>(inputs[2]->addr);
  } else if (inputs.size() == 2) {
    size_t bias_size = conv_param_->output_channel_ * sizeof(float);
    auto zero_bias = static_cast<float *>(malloc(bias_size));
    memset(zero_bias, 0, bias_size);
    bias_addr = zero_bias;
  } else {
    MS_EXCEPTION(ValueError) << "inputs size should be 2 or 3.";
  }
  auto output_addr = reinterpret_cast<float *>(outputs[0]->addr);
  Conv(input_addr, weight_addr, bias_addr, output_addr, conv_param_);

  return true;
}
}  // namespace kernel
}  // namespace mindspore
