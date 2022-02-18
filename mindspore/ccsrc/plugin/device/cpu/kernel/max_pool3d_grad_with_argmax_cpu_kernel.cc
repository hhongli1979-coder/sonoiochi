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

#include "backend/kernel_compiler/cpu/max_pool3d_grad_with_argmax_cpu_kernel.h"
#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kMaxPool3DGradWithArgmaxInputNum = 3;
constexpr size_t kMaxPool3DGradWithArgmaxOutputsNum = 1;
const size_t kzero = 0;
const size_t kone = 1;
const size_t ktwo = 2;
const size_t kthree = 3;
const size_t kfour = 4;
}  // namespace

template <typename DATA_T, typename INDICES_T>
void MaxPool3DGradWithArgmaxCPUKernelMod<DATA_T, INDICES_T>::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);
  x_shape = AnfAlgo::GetInputDeviceShape(kernel_node, kzero);
  grads_shape = AnfAlgo::GetInputDeviceShape(kernel_node, kone);
  y_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, kzero);
  x_dtype = AnfAlgo::GetInputDeviceDataType(kernel_node, kzero);
  argmax_dtype = AnfAlgo::GetInputDeviceDataType(kernel_node, ktwo);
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
void MaxPool3DGradWithArgmaxCPUKernelMod<DATA_T, INDICES_T>::OutPutInitKernel(DATA_T *output, size_t length) {
  for (size_t s = 0; s < length; s++) {
    output[s] = (DATA_T)0;
  }
}

template <typename DATA_T, typename INDICES_T>
void MaxPool3DGradWithArgmaxCPUKernelMod<DATA_T, INDICES_T>::MaxPool3DGradWithArgmaxSingleCompute(
  DATA_T *input_grad, INDICES_T *input_argmax, DATA_T *output_y, size_t iD, size_t iH, size_t iW, size_t oD,
  size_t oH, size_t oW, size_t kD, size_t kH, size_t kW, size_t sD, size_t sH, size_t sW, size_t pD,
  size_t pH, size_t pW, size_t dD, size_t dH, size_t dW) {
  DATA_T *in_grad = input_grad;
  DATA_T *out_y = output_y;
  INDICES_T *argmax = input_argmax;

  /* calculate max points */
  size_t ti, i, j;
  for (ti = 0; ti < oD; ti++) {
    for (i = 0; i < oH; i++) {
      for (j = 0; j < oW; j++) {
        /* retrieve position of max */
        size_t index = ti * oH * oW + i * oW + j;
        size_t maxp = argmax[index];

        if (maxp != -kone) {
          /* update gradient */
          out_y[maxp] += in_grad[index];
        }
      }
    }
  }
}

template <typename DATA_T, typename INDICES_T>
bool MaxPool3DGradWithArgmaxCPUKernelMod<DATA_T, INDICES_T>::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                                                 const std::vector<kernel::AddressPtr> &,
                                                                 const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kMaxPool3DGradWithArgmaxInputNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kMaxPool3DGradWithArgmaxOutputsNum, kernel_name_);                                 
  auto input_grads = reinterpret_cast<DATA_T *>(inputs[kone]->addr);
  auto input_argmax = reinterpret_cast<INDICES_T *>(inputs[ktwo]->addr);
  auto output_y = reinterpret_cast<DATA_T *>(outputs[kzero]->addr);
  auto input_shape_vec = x_shape;
  auto output_shape_vec = grads_shape;
  const size_t in_width = input_shape_vec[kfour];
  const size_t in_height = input_shape_vec[kthree];
  const size_t in_depth = input_shape_vec[ktwo];
  const size_t in_channel = input_shape_vec[kone];
  const size_t in_batch = input_shape_vec[kzero];
  const size_t out_width = output_shape_vec[kfour];
  const size_t out_height = output_shape_vec[kthree];
  const size_t out_depth = output_shape_vec[ktwo];
  const size_t DIM_SIZE1 = 1;
  const size_t DIM_SIZE5 = 5;
  const size_t in_stride = in_width * in_height * in_depth;
  const size_t out_stride = out_width * out_height * out_depth;
  const size_t batch = in_batch * in_channel;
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
  const size_t k_width = ksizeTempList[ktwo];
  const size_t k_height = ksizeTempList[kone];
  const size_t k_depth = ksizeTempList[kzero];
  const size_t s_width = stridesTempList[ktwo];
  const size_t s_height = stridesTempList[kone];
  const size_t s_depth = stridesTempList[kzero];
  const size_t p_width = padsTempList[ktwo];
  const size_t p_height = padsTempList[kone];
  const size_t p_depth = padsTempList[kzero];
  const size_t d_width = dilationTempList[ktwo];
  const size_t d_height = dilationTempList[kone];
  const size_t d_depth = dilationTempList[kzero];
  const size_t length = batch * out_stride;
  if (k_width / ktwo < p_width && k_height / ktwo < p_height && k_depth / ktwo < p_depth) {
    MS_EXCEPTION(ValueError) << "pads should be smaller than or equal to half of kernel size.";
    return false;
  }
  OutPutInitKernel(output_y, length);
  for (size_t i = 0; i < batch; i++) {
    MaxPool3DGradWithArgmaxSingleCompute(input_grads + i * out_stride, input_argmax + i * out_stride,
                                         output_y + i * in_stride, in_depth, in_height, in_width, out_depth, out_height,
                                         out_width, k_depth, k_height, k_width, s_depth, s_height, s_width, p_depth,
                                         p_height, p_width, d_depth, d_height, d_width);
  }
  return true;
}
}  // namespace kernel
}  // namespace mindspore
