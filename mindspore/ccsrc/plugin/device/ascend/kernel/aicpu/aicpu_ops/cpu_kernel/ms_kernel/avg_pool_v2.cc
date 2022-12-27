/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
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

#include "avg_pool_v2.h"

#include <cmath>
#include <string>
#include <vector>

#include "cpu_kernel_utils.h"
#include "cpu_types.h"
#include "kernel_log.h"
#include "status.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

using namespace std;

namespace {
const char *SAvgPoolV2 = "AvgPoolV2";
constexpr int DimSize = 4;
constexpr int InputNum = 1;
constexpr int OutputNum = 1;
constexpr int IndexBatch = 0;
constexpr int IndexChannel = 1;
constexpr int IndexHeight = 2;
constexpr int IndexWeight = 3;
constexpr int Dilation = 1;

struct CalcAttr {
  int64_t input_h;
  int64_t input_w;
  int64_t k_size_h;
  int64_t k_size_w;
  int64_t strides_h;
  int64_t strides_w;
  int64_t pad_h_top;
  int64_t pad_h_bottom;
  int64_t pad_w_left;
  int64_t pad_w_right;
};

struct CalcAttrWithOut {
  int64_t input_h;
  int64_t input_w;
  int64_t k_size_h;
  int64_t k_size_w;
  int64_t strides_h;
  int64_t strides_w;
  int64_t pad_h_top;
  int64_t pad_w_left;
  int64_t output_h;
  int64_t output_w;
};

struct CalcSum {
  int64_t hstart;
  int64_t hend;
  int64_t wstart;
  int64_t wend;
  int64_t input_w;
  int pool_size;
};

#define AVGPOOLV2_COMPUTE_CASE(DTYPE, TYPE, CTX)            \
  case (DTYPE): {                                           \
    uint32_t result = AvgPoolV2Compute<TYPE>(CTX);          \
    if (result != KERNEL_STATUS_OK) {                       \
      KERNEL_LOG_ERROR("AvgPoolV2 kernel Compute failed."); \
      return result;                                        \
    }                                                       \
    break;                                                  \
  }
}  // namespace

namespace aicpu {
uint32_t AvgPoolV2CpuKernel::CheckParam(CpuKernelContext &ctx) {
  Tensor *input_tensor = ctx.Input(0);
  auto input_shape = input_tensor->GetTensorShape();
  std::vector<int64_t> dims = input_shape->GetDimSizes();
  KERNEL_CHECK_FALSE((dims.size() == DimSize), KERNEL_STATUS_PARAM_INVALID,
                     "%s dims size [%zu] must = 4.", SAvgPoolV2, dims.size());
  AttrValue *k_size_ptr = ctx.GetAttr("ksize");
  KERNEL_CHECK_NULLPTR(k_size_ptr, KERNEL_STATUS_PARAM_INVALID,
                       "[%s] get attr ksize fail.", SAvgPoolV2);
  std::vector<int64_t> ksize = k_size_ptr->GetListInt();
  KERNEL_CHECK_FALSE((ksize.size() == DimSize), KERNEL_STATUS_PARAM_INVALID,
                     "%s kernel_size [%d] must be a tuple of four ints.",
                     SAvgPoolV2, ksize.size());
  KERNEL_CHECK_FALSE((ksize[IndexBatch] == 1), KERNEL_STATUS_PARAM_INVALID,
                     "%s kernel size batch [%d] must be 1.", SAvgPoolV2,
                     ksize[IndexBatch]);
  AttrValue *strides_ptr = ctx.GetAttr("strides");
  KERNEL_CHECK_NULLPTR(strides_ptr, KERNEL_STATUS_PARAM_INVALID,
                       "[%s] get attr strides fail.", SAvgPoolV2);
  std::vector<int64_t> strides = strides_ptr->GetListInt();
  KERNEL_CHECK_FALSE((strides.size() == DimSize), KERNEL_STATUS_PARAM_INVALID,
                     "%s strides [%d] must be a tuple of four ints.",
                     SAvgPoolV2, strides.size());
  KERNEL_CHECK_FALSE((strides[IndexBatch] == 1), KERNEL_STATUS_PARAM_INVALID,
                     "%s strides size batch [%d] must be 1.", SAvgPoolV2,
                     strides[IndexBatch]);
  AttrValue *pads_ptr = ctx.GetAttr("pads");
  if (pads_ptr != nullptr) {
    std::vector<int64_t> pads = pads_ptr->GetListInt();
    KERNEL_CHECK_FALSE((pads.size() == DimSize), KERNEL_STATUS_PARAM_INVALID,
                       "%s pads [%d] must be a tuple of four ints.", SAvgPoolV2,
                       pads.size());
  }
  return KERNEL_STATUS_OK;
}

template <typename T>
static void CalSum(struct CalcSum cal, const T *ptr_input, T *ptr_output) {
  int64_t hstart, hend, wstart, wend, input_w;
  int pool_size;
  hstart = cal.hstart;
  hend = cal.hend;
  wstart = cal.wstart;
  wend = cal.wend;
  input_w = cal.input_w;
  pool_size = cal.pool_size;
  T sum = static_cast<T>(0);
  int64_t kx, ky;
  for (ky = hstart; ky < hend; ++ky) {
    for (kx = wstart; kx < wend; ++kx) {
      sum += ptr_input[ky * input_w + kx];
    }
  }
  *ptr_output += (sum / static_cast<T>(pool_size));
}

template <typename T>
static void DoCompute(CpuKernelContext &ctx, T *ptr_output, const T *ptr_input,
                      struct CalcAttrWithOut getAttr, bool exclusive) {
  int64_t input_h = getAttr.input_h, input_w = getAttr.input_w,
          k_size_h = getAttr.k_size_h, k_size_w = getAttr.k_size_w,
          strides_h = getAttr.strides_h, strides_w = getAttr.strides_w,
          pad_h_top = getAttr.pad_h_top, pad_w_left = getAttr.pad_w_left,
          output_h = getAttr.output_h, output_w = getAttr.output_w;
  for (int64_t i = 0; i < output_h * output_w; ++i) {
    ptr_output[i] = static_cast<T>(0);
  }
  for (int64_t yy = 0; yy < output_h; ++yy) {
    for (int64_t xx = 0; xx < output_w; ++xx) {
      int64_t hstart = yy * strides_h - pad_h_top;
      int64_t wstart = xx * strides_w - pad_w_left;
      int64_t hend = std::min(hstart + k_size_h, input_h + pad_h_top);
      int64_t wend = std::min(wstart + k_size_w, input_w + pad_w_left);
      int pool_size = (hend - hstart) * (wend - wstart);
      hstart = std::max(hstart, static_cast<int64_t>(0));
      wstart = std::max(wstart, static_cast<int64_t>(0));
      hend = std::min(hend, input_h);
      wend = std::min(wend, input_w);
      if (hstart >= hend || wstart >= wend) {
        ++ptr_output;
        continue;
      }
      if (exclusive) {
        pool_size = (hend - hstart) * (wend - wstart);
      }
      struct CalcSum cal = {hstart, hend, wstart, wend, input_w, pool_size};
      CalSum<T>(cal, ptr_input, ptr_output);
      ptr_output++;
    }
  }
}

template <typename T>
static void CalBatchChannel(CpuKernelContext &ctx, const int64_t &batch,
                            int64_t &channels, struct CalcAttrWithOut getAttr,
                            bool exclusive) {
  const Tensor &input = *(ctx.Input(0));
  int64_t input_h = getAttr.input_h, input_w = getAttr.input_w,
          output_h = getAttr.output_h, output_w = getAttr.output_w;
  Tensor &output = *(ctx.Output(0));
  T *input_data = static_cast<T *>(input.GetData());
  T *output_data = static_cast<T *>(output.GetData());
  uint32_t cores = CpuKernelUtils::GetCPUNum(ctx);
  int64_t per_unit_size =
      (channels / std::min(std::max(1L, cores - 2L), channels));
  auto pool_compute = [&](int64_t start, int64_t end) {
    for (auto k = start; k < end; ++k) {
      for (int64_t p = 0; p < batch; ++p) {
        T *ptr_output = output_data + p * channels * output_h * output_w +
                        k * output_h * output_w;
        const T *ptr_input = input_data + p * channels * input_h * input_w +
                             k * input_h * input_w;
        DoCompute<T>(ctx, ptr_output, ptr_input, getAttr, exclusive);
      }
    }
  };
  (void)CpuKernelUtils::ParallelFor(ctx, channels, per_unit_size, pool_compute);
}

static void GetOutputSizeVS(const std::string &padding_mode,
                            struct CalcAttr value, bool ceil_mode,
                            int64_t &output_h, int64_t &output_w) {
  int64_t input_h = value.input_h, input_w = value.input_w,
          k_size_h = value.k_size_h, k_size_w = value.k_size_w,
          strides_h = value.strides_h, strides_w = value.strides_w,
          pad_h_top = value.pad_h_top, pad_h_bottom = value.pad_h_bottom,
          pad_w_left = value.pad_w_left, pad_w_right = value.pad_w_right;
  if (padding_mode == "VALID") {
    if (ceil_mode == false) {
      output_h = (input_h - k_size_h) / strides_h + 1;
      output_w = (input_w - k_size_w) / strides_w + 1;
    } else {
      output_h =
          (input_h - k_size_h + pad_h_top + pad_h_bottom + strides_h - 1) /
              strides_h +
          1;
      output_w =
          (input_w - k_size_w + pad_w_left + pad_w_right + strides_w - 1) /
              strides_w +
          1;
    }
  } else if (padding_mode == "SAME") {
    output_h = (input_h + strides_h - 1) / strides_h;
    output_w = (input_w + strides_w - 1) / strides_w;
  }
}

static void ChangeOutH(int64_t &output_h, int64_t &pad_h_top, bool ceil_mode,
                       int64_t &strides_h, const int64_t &input_h) {
  if (ceil_mode) {
    if ((output_h - 1) * strides_h >= input_h + pad_h_top) {
      --output_h;
    }
  }
}

static void ChangeOutW(int64_t &output_w, int64_t &pad_w_left, bool ceil_mode,
                       int64_t &strides_w, const int64_t &input_w) {
  if (ceil_mode) {
    if ((output_w - 1) * strides_w >= input_w + pad_w_left) {
      --output_w;
    }
  }
}

static int64_t Div(int64_t a, int64_t b) { return std::round(a / b); }

static uint32_t GetOutputSize(const std::string &padding_mode,
                              struct CalcAttr value, bool ceil_mode,
                              int64_t &output_h, int64_t &output_w) {
  int64_t input_h, input_w, k_size_h, k_size_w, strides_h, strides_w,
  pad_h_top,
      pad_h_bottom, pad_w_left, pad_w_right;
  input_h = value.input_h, input_w = value.input_w, k_size_h =
  value.k_size_h; k_size_w = value.k_size_w, strides_h = value.strides_h;
  strides_w = value.strides_w, pad_h_top = value.pad_h_top;
  pad_h_bottom = value.pad_h_bottom, pad_w_left = value.pad_w_left;
  pad_w_right = value.pad_w_right;
  if (strides_h < 1 || strides_w < 1) {
    return KERNEL_STATUS_PARAM_INVALID;
  } else {
    if (padding_mode == "VALID" || padding_mode == "SAME") {
      GetOutputSizeVS(padding_mode, value, ceil_mode, output_h, output_w);
    } else if (padding_mode == "CALCULATED") {
      output_h = Div(input_h + pad_h_top + pad_h_bottom -
                     Dilation * (k_size_h - 1) - 1 +
                     (ceil_mode ? strides_h - 1 : 0),
                     strides_h) + 1;
      ChangeOutH(output_h, pad_h_top, ceil_mode, strides_h, input_h);
      output_w = Div(input_w + pad_w_left + pad_w_right -
                     Dilation * (k_size_w - 1) - 1 +
                     (ceil_mode ? strides_w - 1 : 0),
                     strides_w) + 1;
      ChangeOutW(output_w, pad_w_left, ceil_mode, strides_w, input_w);
    }
  }
  return KERNEL_STATUS_OK;
}

static void GetAttrVector(CpuKernelContext &ctx, std::vector<int64_t> &dims,
                          std::vector<int64_t> &ksize,
                          std::vector<int64_t> &strides,
                          std::vector<int64_t> &pads) {
  Tensor *input_tensor = ctx.Input(0);
  auto input_shape = input_tensor->GetTensorShape();
  dims = input_shape->GetDimSizes();
  AttrValue *k_size_ptr = ctx.GetAttr("ksize");
  ksize = k_size_ptr->GetListInt();
  AttrValue *strides_ptr = ctx.GetAttr("strides");
  strides = strides_ptr->GetListInt();
  AttrValue *pads_ptr = ctx.GetAttr("pads");
  std::vector<int64_t> default_pads = {0, 0, 0, 0};
  pads = pads_ptr != nullptr ? pads_ptr->GetListInt() : default_pads;
}

static void GetAttrBool(CpuKernelContext &ctx, bool &ceil_mode,
                        bool &global_pooling, bool &exclusive) {
  AttrValue *ceil_mode_ptr = ctx.GetAttr("ceil_mode");
  ceil_mode = ceil_mode_ptr != nullptr ? ceil_mode_ptr->GetBool() : false;
  AttrValue *global_pooling_ptr = ctx.GetAttr("global_pooling");
  global_pooling =
      global_pooling_ptr != nullptr ? global_pooling_ptr->GetBool() : false;
  AttrValue *exclusive_ptr = ctx.GetAttr("exclusive");
  exclusive = exclusive_ptr != nullptr ? exclusive_ptr->GetBool() : true;
}

static void GetAttrString(CpuKernelContext &ctx, std::string &padding_mode,
                          std::string &data_format) {
  AttrValue *padding_mode_ptr = ctx.GetAttr("padding_mode");
  padding_mode = padding_mode_ptr != nullptr ? padding_mode_ptr->GetString()
                                             : "CALCULATED";
  AttrValue *data_format_ptr = ctx.GetAttr("data_format");
  data_format =
      data_format_ptr != nullptr ? data_format_ptr->GetString() : "NCHW";
}

template <typename T>
uint32_t AvgPoolV2CpuKernel::AvgPoolV2Compute(CpuKernelContext &ctx) {
  std::vector<int64_t> dims, ksize, strides, pads;
  bool ceil_mode, global_pooling, exclusive;
  std::string padding_mode, data_format;
  GetAttrVector(ctx, dims, ksize, strides, pads);
  GetAttrBool(ctx, ceil_mode, global_pooling, exclusive);
  GetAttrString(ctx, padding_mode, data_format);
  int64_t batch = dims[IndexBatch], channels, input_h, input_w, k_size_h,
          k_size_w, strides_h, strides_w, pad_h_top, pad_w_left, pad_h_bottom,
          pad_w_right;
  if (data_format == "NCHW" || data_format == "NC1HWC0") {
    input_w = dims[IndexWeight], input_h = dims[IndexHeight],
    k_size_h = ksize[IndexHeight], channels = dims[IndexChannel],
    k_size_w = ksize[IndexWeight], strides_h = strides[IndexHeight],
    strides_w = strides[IndexWeight];
  } else if (data_format == "NHWC") {
    channels = dims[IndexWeight], input_h = dims[IndexChannel],
    input_w = dims[IndexHeight], k_size_h = ksize[IndexChannel],
    k_size_w = ksize[IndexHeight], strides_h = strides[IndexChannel],
    strides_w = strides[IndexHeight];
  } else {
    return KERNEL_STATUS_PARAM_INVALID;
  }
  if (global_pooling) {
    k_size_h = input_h, k_size_w = input_w, pads = {0, 0, 0, 0};
  }
  pad_h_top = pads[IndexBatch], pad_h_bottom = pads[IndexChannel],
  pad_w_left = pads[IndexHeight], pad_w_right = pads[IndexWeight];
  int64_t output_h = 0, output_w = 0;
  struct CalcAttr getValue = {input_h,    input_w,    k_size_h,  k_size_w,
                              strides_h,  strides_w,  pad_h_top, pad_h_bottom,
                              pad_w_left, pad_w_right};
  auto status =
      GetOutputSize(padding_mode, getValue, ceil_mode, output_h, output_w);
  struct CalcAttrWithOut getValueWithOut = {
      input_h,   input_w,   k_size_h,   k_size_w, strides_h,
      strides_w, pad_h_top, pad_w_left, output_h, output_w};
  if (status == KERNEL_STATUS_PARAM_INVALID) {
    return KERNEL_STATUS_PARAM_INVALID;
  } else {
    CalBatchChannel<T>(ctx, batch, channels, getValueWithOut, exclusive);
  }
  return KERNEL_STATUS_OK;
}

uint32_t AvgPoolV2CpuKernel::Compute(CpuKernelContext &ctx) {
  KERNEL_HANDLE_ERROR(NormalCheck(ctx, InputNum, OutputNum),
                      "AvgPoolV2 check input and output number failed.");
  KERNEL_CHECK_FALSE((CheckParam(ctx) == KERNEL_STATUS_OK),
                     KERNEL_STATUS_PARAM_INVALID, "CheckParam failed.");
  Tensor *input_tensor = ctx.Input(0);
  DataType dt = static_cast<DataType>(input_tensor->GetDataType());
  switch (dt) {
    AVGPOOLV2_COMPUTE_CASE(DT_FLOAT, float, ctx)
    AVGPOOLV2_COMPUTE_CASE(DT_FLOAT16, Eigen::half, ctx)
    AVGPOOLV2_COMPUTE_CASE(DT_DOUBLE, double, ctx)
    default:
      KERNEL_LOG_WARN("AvgPoolV2 kernels does not support this data type [%d].",
                      dt);
      return KERNEL_STATUS_PARAM_INVALID;
  }
  return KERNEL_STATUS_OK;
}
REGISTER_CPU_KERNEL(SAvgPoolV2, AvgPoolV2CpuKernel);
}  // namespace aicpu