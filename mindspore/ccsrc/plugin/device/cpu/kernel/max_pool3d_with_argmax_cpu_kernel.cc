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
 * once_compute_thread_sizetributed under the License is
 * once_compute_thread_sizetributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
 * CONDITIONS OF ANY KIND, either express or implied. See the License for the
 * specific language governing permissions and limitations under the License.
 */

#include "backend/kernel_compiler/cpu/max_pool3d_with_argmax_cpu_kernel.h"
#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kMaxPool3DWithArgmaxInputNum = 1;
constexpr size_t kMaxPool3DWithArgmaxOutputsNum = 2;
const int64_t kzero = 0;
const int64_t kone = 1;
const int64_t ktwo = 2;
const int64_t kthree = 3;
const int64_t kfour = 4;
}  // namespace

template <typename DATA_T, typename INDICES_T>
void MaxPool3DWithArgmaxCPUKernelMod<DATA_T, INDICES_T>::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);
  x_shape = AnfAlgo::GetInputDeviceShape(kernel_node, kzero);
  y_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, kzero);
  argmax_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, kone);
  x_dtype = AnfAlgo::GetInputDeviceDataType(kernel_node, kzero);
  argmax_dtype = AnfAlgo::GetOutputDeviceDataType(kernel_node, kone);
  auto prim = AnfAlgo::GetCNodePrimitive(kernel_node);
  auto ksize_addr = prim->GetAttr("ksize");
  auto strides_addr = prim->GetAttr("strides");
  auto pads_addr = prim->GetAttr("pads");
  auto dilation_addr = prim->GetAttr("dilation");
  if (ksize_addr->isa<Int64Imm>()) {
    ksizeInt = AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "ksize");
    ksizeList.push_back(ksizeInt);
  } else {
    ksizeList = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(kernel_node, "ksize");
  }
  if (strides_addr->isa<Int64Imm>()) {
    stridesInt = AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "strides");
    stridesList.push_back(stridesInt);
  } else {
    stridesList = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(kernel_node, "strides");
  }
  if (pads_addr->isa<Int64Imm>()) {
    padsInt = AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "pads");
    padsList.push_back(padsInt);
  } else {
    padsList = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(kernel_node, "pads");
  }
  if (dilation_addr->isa<Int64Imm>()) {
    dilationInt = AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "dilation");
    dilationList.push_back(dilationInt);
  } else {
    dilationList = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(kernel_node, "dilation");
  }
}

template <typename DATA_T, typename INDICES_T>
void MaxPool3DWithArgmaxCPUKernelMod<DATA_T, INDICES_T>::MaxPool3DWithArgmaxSingleCompute(
  DATA_T *input, DATA_T *output_y, INDICES_T *output_argmax, int64_t iD, int64_t iH, int64_t iW, int64_t oD, int64_t oH,
  int64_t oW, int64_t kD, int64_t kH, int64_t kW, int64_t sD, int64_t sH, int64_t sW, int64_t pD, int64_t pH,
  int64_t pW, int64_t dD, int64_t dH, int64_t dW) {
  int64_t i, j, ti;
  DATA_T *ip = input;
  for (ti = 0; ti < oD; ti++) {
    for (i = 0; i < oH; i++) {
      for (j = 0; j < oW; j++) {
        int64_t start_t = ti * sD - pD;
        int64_t start_h = i * sH - pH;
        int64_t start_w = j * sW - pW;

        int64_t end_t = std::min(start_t + (kD - kone) * dD + kone, iD);
        int64_t end_h = std::min(start_h + (kH - kone) * dH + kone, iH);
        int64_t end_w = std::min(start_w + (kW - kone) * dW + kone, iW);

        while (start_t < 0) {
          start_t += dD;
        }
        while (start_h < 0) {
          start_h += dH;
        }
        while (start_w < 0) {
          start_w += dW;
        }

        DATA_T *op = output_y + ti * oW * oH + i * oW + j;
        INDICES_T *indzp = output_argmax + ti * oW * oH + i * oW + j;

        INDICES_T maxindex = start_t * iH * iW + start_h * iW + start_w;
        DATA_T maxval = -std::numeric_limits<DATA_T>::infinity();

        for (int64_t z = start_t; z < end_t; z += dD) {
          for (int64_t y = start_h; y < end_h; y += dH) {
            for (int64_t x = start_w; x < end_w; x += dW) {
              INDICES_T index = z * iH * iW + y * iW + x;
              DATA_T val = ip[index];
              if ((val > maxval) || std::isnan(static_cast<double>(val))) {
                maxval = (DATA_T)val;
                maxindex = index;
              }
            }
          }
        }

        // store location of max
        *indzp = maxindex;

        /* set output to local max */
        *op = maxval;
      }
    }
  }
}

template <typename DATA_T, typename INDICES_T>
bool MaxPool3DWithArgmaxCPUKernelMod<DATA_T, INDICES_T>::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                                             const std::vector<kernel::AddressPtr> &,
                                                             const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kMaxPool3DWithArgmaxInputNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kMaxPool3DWithArgmaxOutputsNum, kernel_name_); 
  auto input_x = reinterpret_cast<DATA_T *>(inputs[kzero]->addr);
  auto output_y = reinterpret_cast<DATA_T *>(outputs[kzero]->addr);
  auto output_argmax = reinterpret_cast<INDICES_T *>(outputs[kone]->addr);
  auto input_shape_vec = x_shape;
  auto output_shape_vec = y_shape;
  const int64_t in_width = input_shape_vec[kfour];
  const int64_t in_height = input_shape_vec[kthree];
  const int64_t in_depth = input_shape_vec[ktwo];
  const int64_t in_channel = input_shape_vec[kone];
  const int64_t in_batch = input_shape_vec[kzero];
  const int64_t out_width = output_shape_vec[kfour];
  const int64_t out_height = output_shape_vec[kthree];
  const int64_t out_depth = output_shape_vec[ktwo];
  const size_t DIM_SIZE1 = 1;
  const size_t DIM_SIZE5 = 5;
  const int64_t batch = in_batch * in_channel;
  const int64_t in_stride = in_width * in_height * in_depth;
  const int64_t out_stride = out_width * out_height * out_depth;
  std::vector<int64_t> ksizeTempList;
  if (ksizeList.size() == DIM_SIZE1) {
    ksizeTempList.push_back(ksizeList[kzero]);
    ksizeTempList.push_back(ksizeList[kzero]);
    ksizeTempList.push_back(ksizeList[kzero]);
  } else {
    ksizeTempList.push_back(ksizeList[kzero]);
    ksizeTempList.push_back(ksizeList[kone]);
    ksizeTempList.push_back(ksizeList[ktwo]);
  }
  std::vector<int64_t> stridesTempList;
  if (stridesList.size() == DIM_SIZE1) {
    stridesTempList.push_back(stridesList[kzero]);
    stridesTempList.push_back(stridesList[kzero]);
    stridesTempList.push_back(stridesList[kzero]);
  } else {
    stridesTempList.push_back(stridesList[kzero]);
    stridesTempList.push_back(stridesList[kone]);
    stridesTempList.push_back(stridesList[ktwo]);
  }
  std::vector<int64_t> padsTempList;
  if (padsList.size() == DIM_SIZE1) {
    padsTempList.push_back(padsList[kzero]);
    padsTempList.push_back(padsList[kzero]);
    padsTempList.push_back(padsList[kzero]);
  } else {
    padsTempList.push_back(padsList[kzero]);
    padsTempList.push_back(padsList[kone]);
    padsTempList.push_back(padsList[ktwo]);
  }
  std::vector<int64_t> dilationTempList;
  if (dilationList.size() == DIM_SIZE1) {
    dilationTempList.push_back(dilationList[kzero]);
    dilationTempList.push_back(dilationList[kzero]);
    dilationTempList.push_back(dilationList[kzero]);
  } else if (dilationList.size() == DIM_SIZE5) {
    dilationTempList.push_back(dilationList[ktwo]);
    dilationTempList.push_back(dilationList[kthree]);
    dilationTempList.push_back(dilationList[kfour]);
  } else {
    dilationTempList.push_back(dilationList[kzero]);
    dilationTempList.push_back(dilationList[kone]);
    dilationTempList.push_back(dilationList[ktwo]);
  }
  const int64_t k_width = ksizeTempList[ktwo];
  const int64_t k_height = ksizeTempList[kone];
  const int64_t k_depth = ksizeTempList[kzero];
  const int64_t s_width = stridesTempList[ktwo];
  const int64_t s_height = stridesTempList[kone];
  const int64_t s_depth = stridesTempList[kzero];
  const int64_t p_width = padsTempList[ktwo];
  const int64_t p_height = padsTempList[kone];
  const int64_t p_depth = padsTempList[kzero];
  const int64_t d_width = dilationTempList[ktwo];
  const int64_t d_height = dilationTempList[kone];
  const int64_t d_depth = dilationTempList[kzero];
  if (k_width / ktwo < p_width && k_height / ktwo < p_height && k_depth / ktwo < p_depth) {
    MS_EXCEPTION(ValueError) << "pads should be smaller than or equal to half of kernel size.";
    return false;
  }
  for (int64_t i = 0; i < batch; i++) {
    MaxPool3DWithArgmaxSingleCompute(input_x + i * in_stride, output_y + i * out_stride, output_argmax + i * out_stride,
                                     in_depth, in_height, in_width, out_depth, out_height, out_width, k_depth, k_height,
                                     k_width, s_depth, s_height, s_width, p_depth, p_height, p_width, d_depth, d_height,
                                     d_width);
  }
  return true;
}
}  // namespace kernel
}  // namespace mindspore
