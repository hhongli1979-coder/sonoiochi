/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022-2022. All rights reserved.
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

#include "grid_sampler_2d_grad.h"

#include "cpu_kernel_utils.h"
#include "iostream"
#include "utils/eigen_tensor.h"

using namespace std;
namespace {
const char *kGridSampler2DGrad = "GridSampler2DGrad";
const uint32_t kInputNum = 3;
const uint32_t kOutputNum = 2;
}  // namespace

namespace aicpu {
uint32_t GridSampler2DGradCpuKernel::Compute(CpuKernelContext &ctx) {
  KERNEL_HANDLE_ERROR(
      NormalCheck(ctx, kInputNum, kOutputNum),
      "GridSampler2DGrad check input and output number failed.");
  Tensor *grad_data = ctx.Input(0);
  Tensor *x_data = ctx.Input(1);
  Tensor *grid_data = ctx.Input(2);
  DataType grad_type = grad_data->GetDataType();
  DataType x_type = x_data->GetDataType();
  DataType grid_type = grid_data->GetDataType();
  if (grad_type != x_type || x_type != grid_type) {
    KERNEL_LOG_ERROR(
        "Input[0], input[1] and input[2] must have same dtype, but get [%s], "
        "[%s] and [%s].",
        DTypeStr(grad_type).c_str(), DTypeStr(x_type).c_str(),
        DTypeStr(grid_type).c_str());
    return KERNEL_STATUS_PARAM_INVALID;
  }
  uint32_t ret;
  switch (x_type) {
    case (DT_FLOAT16):
      ret = GridSampler2DGradComputeHalf(ctx);
      if (ret != KERNEL_STATUS_OK) {
        KERNEL_LOG_ERROR("GridSampler2DGrad kernel compute failed.");
        return ret;
      }
      break;
    case (DT_FLOAT):
      ret = GridSampler2DGradCompute<float>(ctx);
      if (ret != KERNEL_STATUS_OK) {
        KERNEL_LOG_ERROR("GridSampler2DGrad kernel compute failed.");
        return ret;
      }
      break;
    case (DT_DOUBLE):
      ret = GridSampler2DGradCompute<double>(ctx);
      if (ret != KERNEL_STATUS_OK) {
        KERNEL_LOG_ERROR("GridSampler2DGrad kernel compute failed.");
        return ret;
      }
      break;
    default:
      KERNEL_LOG_ERROR("Input data type[%s] not supported.",
                       DTypeStr(x_type).c_str());
      return KERNEL_STATUS_PARAM_INVALID;
  }
  return KERNEL_STATUS_OK;
};

uint32_t GetAttrValue(CpuKernelContext &ctx, GridInterp &interp,
                      GridPadding &padding, bool &align_corners) {
  AttrValue *attr1 = ctx.GetAttr("interpolation_mode");
  std::string interpolation_mode;
  interpolation_mode = (attr1 == nullptr) ? "bilinear" : attr1->GetString();
  if (interpolation_mode != "bilinear" && interpolation_mode != "nearest") {
    KERNEL_LOG_ERROR(
        "The value of interpolation_mode must be bilinear or nearest, but get "
        "[%s].",
        interpolation_mode.c_str());
    return KERNEL_STATUS_PARAM_INVALID;
  }
  if (interpolation_mode == "bilinear")
    interp = GridInterp::Bilinear;
  else
    interp = GridInterp::Nearest;
  AttrValue *attr2 = ctx.GetAttr("padding_mode");
  std::string padding_mode;
  padding_mode = (attr2 == nullptr) ? "zeros" : attr2->GetString();
  if (padding_mode != "zeros" && padding_mode != "border" &&
      padding_mode != "reflection") {
    KERNEL_LOG_ERROR(
        "The value of padding_mode must be one of border, reflection and "
        "zeros, but get [%s].",
        padding_mode.c_str());
    return KERNEL_STATUS_PARAM_INVALID;
  }
  if (padding_mode == "zeros")
    padding = GridPadding::Zeros;
  else if (padding_mode == "border")
    padding = GridPadding::Border;
  else
    padding = GridPadding::Reflection;
  AttrValue *attr3 = ctx.GetAttr("align_corners");
  align_corners = (attr3 == nullptr) ? false : attr3->GetBool();
  return KERNEL_STATUS_OK;
}

template <typename T, GridInterp interp, GridPadding padding,
          bool align_corners>
void HandleCase(int64_t N, TensorAcc<T, INPUT_NUM4> &gInp_acc,
                TensorAcc<T, INPUT_NUM4> &gGrid_acc,
                TensorAcc<T, INPUT_NUM4> &gOut_acc,
                TensorAcc<T, INPUT_NUM4> &inp_acc,
                TensorAcc<T, INPUT_NUM4> &grid_acc) {
  ApplyGridSample<T, INPUT_NUM2, interp, padding, align_corners> grid_sample(
      inp_acc);
  for (int64_t n = 0; n < N; ++n) {
    auto gInp_slice = gInp_acc[n];
    auto gGrid_slice = gGrid_acc[n];
    auto gOut_slice = gOut_acc[n];
    auto inp_slice = inp_acc[n];
    grid_sample_2d_grid_slice_iterator(
        grid_acc[n], [&](const Vecbit<T> &grid_x, const Vecbit<T> &grid_y,
                         int64_t spatial_offset, int64_t len) {
          grid_sample.backward(gInp_slice, gGrid_slice, gOut_slice, inp_slice,
                               spatial_offset, grid_x, grid_y, len);
        });
  }
}

template <typename T, bool align_corners>
void bininear_call_true(int64_t N, TensorAcc<T, INPUT_NUM4> &gInp_acc,
                        TensorAcc<T, INPUT_NUM4> &gGrid_acc,
                        TensorAcc<T, INPUT_NUM4> &gOut_acc,
                        TensorAcc<T, INPUT_NUM4> &inp_acc,
                        TensorAcc<T, INPUT_NUM4> &grid_acc,
                        GridPadding padding) {
  switch (static_cast<GridPadding>(padding)) {
    case GridPadding::Zeros:
      HandleCase<T, GridInterp::Bilinear, GridPadding::Zeros, true>(
          N, gInp_acc, gGrid_acc, gOut_acc, inp_acc, grid_acc);
      break;
    case GridPadding::Border:
      HandleCase<T, GridInterp::Bilinear, GridPadding::Border, true>(
          N, gInp_acc, gGrid_acc, gOut_acc, inp_acc, grid_acc);
      break;
    case GridPadding::Reflection:
      HandleCase<T, GridInterp::Bilinear, GridPadding::Reflection, true>(
          N, gInp_acc, gGrid_acc, gOut_acc, inp_acc, grid_acc);
      break;
    default:
      KERNEL_LOG_ERROR("padding error.");
      break;
  }
}

template <typename T, bool align_corners>
void nearest_call_true(int64_t N, TensorAcc<T, INPUT_NUM4> &gInp_acc,
                       TensorAcc<T, INPUT_NUM4> &gGrid_acc,
                       TensorAcc<T, INPUT_NUM4> &gOut_acc,
                       TensorAcc<T, INPUT_NUM4> &inp_acc,
                       TensorAcc<T, INPUT_NUM4> &grid_acc,
                       GridPadding padding) {
  switch (static_cast<GridPadding>(padding)) {
    case GridPadding::Zeros:
      HandleCase<T, GridInterp::Nearest, GridPadding::Zeros, true>(
          N, gInp_acc, gGrid_acc, gOut_acc, inp_acc, grid_acc);
      break;
    case GridPadding::Border:
      HandleCase<T, GridInterp::Nearest, GridPadding::Border, true>(
          N, gInp_acc, gGrid_acc, gOut_acc, inp_acc, grid_acc);
      break;
    case GridPadding::Reflection:
      HandleCase<T, GridInterp::Nearest, GridPadding::Reflection, true>(
          N, gInp_acc, gGrid_acc, gOut_acc, inp_acc, grid_acc);
      break;
    default:
      KERNEL_LOG_ERROR("padding error.");
      break;
  }
}

template <typename T, bool align_corners>
void bininear_call_false(int64_t N, TensorAcc<T, INPUT_NUM4> &gInp_acc,
                         TensorAcc<T, INPUT_NUM4> &gGrid_acc,
                         TensorAcc<T, INPUT_NUM4> &gOut_acc,
                         TensorAcc<T, INPUT_NUM4> &inp_acc,
                         TensorAcc<T, INPUT_NUM4> &grid_acc,
                         GridPadding padding) {
  switch (static_cast<GridPadding>(padding)) {
    case GridPadding::Zeros:
      HandleCase<T, GridInterp::Bilinear, GridPadding::Zeros, false>(
          N, gInp_acc, gGrid_acc, gOut_acc, inp_acc, grid_acc);
      break;
    case GridPadding::Border:
      HandleCase<T, GridInterp::Bilinear, GridPadding::Border, false>(
          N, gInp_acc, gGrid_acc, gOut_acc, inp_acc, grid_acc);
      break;
    case GridPadding::Reflection:
      HandleCase<T, GridInterp::Bilinear, GridPadding::Reflection, false>(
          N, gInp_acc, gGrid_acc, gOut_acc, inp_acc, grid_acc);
      break;
    default:
      KERNEL_LOG_ERROR("padding error.");
      break;
  }
}

template <typename T, bool align_corners>
void nearest_call_false(int64_t N, TensorAcc<T, INPUT_NUM4> &gInp_acc,
                        TensorAcc<T, INPUT_NUM4> &gGrid_acc,
                        TensorAcc<T, INPUT_NUM4> &gOut_acc,
                        TensorAcc<T, INPUT_NUM4> &inp_acc,
                        TensorAcc<T, INPUT_NUM4> &grid_acc,
                        GridPadding padding) {
  switch (static_cast<GridPadding>(padding)) {
    case GridPadding::Zeros:
      HandleCase<T, GridInterp::Nearest, GridPadding::Zeros, false>(
          N, gInp_acc, gGrid_acc, gOut_acc, inp_acc, grid_acc);
      break;
    case GridPadding::Border:
      HandleCase<T, GridInterp::Nearest, GridPadding::Border, false>(
          N, gInp_acc, gGrid_acc, gOut_acc, inp_acc, grid_acc);
      break;
    case GridPadding::Reflection:
      HandleCase<T, GridInterp::Nearest, GridPadding::Reflection, false>(
          N, gInp_acc, gGrid_acc, gOut_acc, inp_acc, grid_acc);
      break;
    default:
      KERNEL_LOG_ERROR("padding error.");
      break;
  }
}

template <typename T>
uint32_t GridSampler2DGradCpuKernel::GridSampler2DGradCompute(
    CpuKernelContext &ctx) {
  Tensor *grad_data = ctx.Input(0);
  auto grad_shape = grad_data->GetTensorShape();
  auto grad_dims = grad_shape->GetDimSizes();
  Tensor *x_data = ctx.Input(1);
  auto x_shape = x_data->GetTensorShape();
  auto x_dims = x_shape->GetDimSizes();
  Tensor *grid_data = ctx.Input(2);
  auto grid_shape = grid_data->GetTensorShape();
  auto grid_dims = grid_shape->GetDimSizes();
  if (grad_dims[0] != x_dims[0] || grid_dims[0] != x_dims[0] ||
      grid_dims[INPUT_NUM3] != INPUT_NUM2) {
    KERNEL_LOG_ERROR("The shape of grid [%d, %d, %d, %d] is invalid.",
                     grid_dims[0], grid_dims[1], grid_dims[INPUT_NUM2],
                     grid_dims[INPUT_NUM2]);
    return KERNEL_STATUS_PARAM_INVALID;
  }
  Tensor *dx_data = ctx.Output(0);
  T *dx_data_addr = static_cast<T *>(dx_data->GetData());
  auto dx_shape = dx_data->GetTensorShape();
  auto dx_dims = dx_shape->GetDimSizes();
  int64_t dx_data_num = dx_data->NumElements();
  for (int64_t i = 0; i < dx_data_num; i++) {
    dx_data_addr[i] = static_cast<T>(0);
  }
  Tensor *dgrid_data = ctx.Output(1);
  auto dgrid_shape = dgrid_data->GetTensorShape();
  auto dgrid_dims = dgrid_shape->GetDimSizes();
  GridInterp interp;
  GridPadding padding;
  bool align_corners;
  (void)GetAttrValue(ctx, interp, padding, align_corners);
  Tensor *input = x_data;
  Tensor *grad_output_ = grad_data;
  Tensor *grid = grid_data;
  Tensor *grad_input = dx_data;
  Tensor *grad_grid = dgrid_data;
  auto input_shape = x_data->GetTensorShape();
  auto input_dims = input_shape->GetDimSizes();
  auto N = input_dims[0];
  auto gInp_acc = accessor<T, 4>(grad_input);
  auto gGrid_acc = accessor<T, 4>(grad_grid);
  auto gOut_acc = accessor<T, 4>(grad_output_);
  auto inp_acc = accessor<T, 4>(input);
  auto grid_acc = accessor<T, 4>(grid);
  if (align_corners) {
    switch (static_cast<GridInterp>(interp)) {
      case GridInterp::Bilinear:
        bininear_call_true<T, true>(N, gInp_acc, gGrid_acc, gOut_acc, inp_acc,
                                    grid_acc, padding);
        break;
      case GridInterp::Nearest:
        nearest_call_true<T, true>(N, gInp_acc, gGrid_acc, gOut_acc, inp_acc,
                                   grid_acc, padding);
        break;
      default:
        KERNEL_LOG_ERROR("Interpolation Error.");
        return KERNEL_STATUS_PARAM_INVALID;
    }
  } else {
    switch (static_cast<GridInterp>(interp)) {
      case GridInterp::Bilinear:
        bininear_call_false<T, false>(N, gInp_acc, gGrid_acc, gOut_acc, inp_acc,
                                      grid_acc, padding);
        break;
      case GridInterp::Nearest:
        nearest_call_false<T, false>(N, gInp_acc, gGrid_acc, gOut_acc, inp_acc,
                                     grid_acc, padding);
        break;
      default:
        KERNEL_LOG_ERROR("Interpolation Error.");
        return KERNEL_STATUS_PARAM_INVALID;
    }
  }
  return KERNEL_STATUS_OK;
}

uint32_t GridSampler2DGradCpuKernel::GridSampler2DGradComputeHalf(
    CpuKernelContext &ctx) {
  Tensor *grad_data = ctx.Input(0);
  auto grad_shape = grad_data->GetTensorShape();
  auto grad_dims = grad_shape->GetDimSizes();
  Tensor *x_data = ctx.Input(1);
  auto x_shape = x_data->GetTensorShape();
  auto x_dims = x_shape->GetDimSizes();
  Tensor *grid_data = ctx.Input(2);
  auto grid_shape = grid_data->GetTensorShape();
  auto grid_dims = grid_shape->GetDimSizes();
  if (grad_dims[0] != x_dims[0] || grid_dims[0] != x_dims[0] ||
      grid_dims[INPUT_NUM3] != INPUT_NUM2) {
    KERNEL_LOG_ERROR("The shape of grid [%d, %d, %d, %d] is invalid.",
                     grid_dims[0], grid_dims[1], grid_dims[INPUT_NUM2],
                     grid_dims[INPUT_NUM3]);
    return KERNEL_STATUS_PARAM_INVALID;
  }
  Tensor *dx_data = ctx.Output(0);
  float *dx_data_addr = static_cast<float *>(dx_data->GetData());
  auto dx_shape = dx_data->GetTensorShape();
  auto dx_dims = dx_shape->GetDimSizes();
  int64_t dx_data_num = dx_data->NumElements();
  for (int64_t i = 0; i < dx_data_num; i++) {
    dx_data_addr[i] = static_cast<float>(0);
  }
  Tensor *dgrid_data = ctx.Output(1);
  auto dgrid_shape = dgrid_data->GetTensorShape();
  auto dgrid_dims = dgrid_shape->GetDimSizes();
  GridInterp interp;
  GridPadding padding;
  bool align_corners;
  (void)GetAttrValue(ctx, interp, padding, align_corners);
  Tensor *input = x_data;
  Tensor *grad_output_ = grad_data;
  Tensor *grid = grid_data;
  Tensor *grad_input = dx_data;
  Tensor *grad_grid = dgrid_data;
  auto input_shape = x_data->GetTensorShape();
  auto input_dims = input_shape->GetDimSizes();
  auto N = input_dims[0];

  auto gInp_acc = accessor<float, 4>(grad_input);
  auto gGrid_acc = accessor<float, 4>(grad_grid);
  auto gOut_acc = accessor<float, 4>(grad_output_);
  auto inp_acc = accessor<float, 4>(input);
  auto grid_acc = accessor<float, 4>(grid);
  if (align_corners) {
    switch (static_cast<GridInterp>(interp)) {
      case GridInterp::Bilinear:
        bininear_call_true<float, true>(N, gInp_acc, gGrid_acc, gOut_acc,
                                        inp_acc, grid_acc, padding);
        break;
      case GridInterp::Nearest:
        nearest_call_true<float, true>(N, gInp_acc, gGrid_acc, gOut_acc,
                                       inp_acc, grid_acc, padding);
        break;
      default:
        KERNEL_LOG_ERROR("Interpolation Error.");
        return KERNEL_STATUS_PARAM_INVALID;
    }
  } else {
    switch (static_cast<GridInterp>(interp)) {
      case GridInterp::Bilinear:
        bininear_call_false<float, false>(N, gInp_acc, gGrid_acc, gOut_acc,
                                          inp_acc, grid_acc, padding);
        break;
      case GridInterp::Nearest:
        nearest_call_false<float, false>(N, gInp_acc, gGrid_acc, gOut_acc,
                                         inp_acc, grid_acc, padding);
        break;
      default:
        KERNEL_LOG_ERROR("Interpolation Error.");
        return KERNEL_STATUS_PARAM_INVALID;
    }
  }
  return KERNEL_STATUS_OK;
}
REGISTER_CPU_KERNEL(kGridSampler2DGrad, GridSampler2DGradCpuKernel);
}  // namespace aicpu
