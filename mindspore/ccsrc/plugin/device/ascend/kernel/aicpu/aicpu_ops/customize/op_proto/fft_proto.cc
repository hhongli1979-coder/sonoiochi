/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2023. All rights reserved.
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

#include "custom_op_proto/cust_math_ops.h"
#include "register/op_impl_registry.h"
#include "utils/util.h"
#include "utils/common_shape_fns.h"
#include "utils/op_common_util.h"
#include "utils/op_const.h"
#include "cpu_kernel/utils/fft_helper.h"

namespace ge {

DataType FFTGetType(bool is_double_type, bool is_float_prim) {
  DataType y_dtype;
  if (is_double_type && is_float_prim) {
    y_dtype = DT_DOUBLE;
  }
  if (is_double_type && !is_float_prim) {
    y_dtype = DT_COMPLEX128;
  }
  if (!is_double_type && is_float_prim) {
    y_dtype = DT_FLOAT;
  }
  if (!is_double_type && !is_float_prim) {
    y_dtype = DT_COMPLEX64;
  }
  return y_dtype;
}

IMPLEMT_COMMON_INFERFUNC(FFTBaseInferShape) {
  auto input_desc = op.GetInputDescByName("input");
  auto out_desc = op.GetOutputDescByName("y");
  auto op_name = aicpu::GetOpName(op.GetOpType());

  DataType x_dtype = input_desc.GetDataType();

  static const std::vector<std::string> float_prim = {"HFFT", "IRFFT"};
  static const std::vector<DataType> double_type = {DT_DOUBLE, DT_COMPLEX128};

  bool is_double_type = std::any_of(double_type.begin(), double_type.end(),
                                    [&x_dtype](const DataType &type_id) { return x_dtype == type_id; });
  bool is_float_prim = std::find(float_prim.begin(), float_prim.end(), op_name) != float_prim.end();

  DataType y_dtype = FFTGetType(is_double_type, is_float_prim);
  out_desc.SetDataType(y_dtype);

  bool unknown_rank_shape = IsUnknownRankShape(input_desc.GetShape());
  if (unknown_rank_shape) {
    out_desc.SetShape(ge::Shape(UNKNOWN_RANK));
    OP_LOGD(TbeGetName(op).c_str(), "output shape:%s", to_string(out_desc.GetShape()).c_str());
    op.UpdateOutputDesc("y", out_desc);
    return GRAPH_SUCCESS;
  }

  size_t x_rank = input_desc.GetShape().GetDimNum();
  auto input_shape_dims = input_desc.GetShape().GetDims();
  vector<int64_t> output_shape_dims(input_shape_dims.begin(), input_shape_dims.end());
  const vector<string> depend_names = {"n", "dim"};
  PREPARE_DYNAMIC_SHAPE(depend_names);

  // infer output shape based on 'n' and 'dim'
  Tensor dim_data;
  op.GetInputConstData("dim", dim_data);
  DataType dim_dtype = op.GetInputDescByName("dim").GetDataType();
  std::vector<int64_t> const_vec_dim;
  GetConstValue(op, dim_data, dim_dtype, const_vec_dim);
  int64_t dim = const_vec_dim[0];
  dim = dim < 0 ? static_cast<int64_t>(x_rank) + dim : dim;

  Tensor n_data;
  if (op.GetInputConstData("n", n_data) == GRAPH_SUCCESS) {
    DataType dtype = op.GetInputDescByName("n").GetDataType();
    std::vector<int64_t> const_vec;
    GetConstValue(op, n_data, dtype, const_vec);
    int64_t n = const_vec[0];
    output_shape_dims[dim] = n;
    if (op_name == "IHFFT" || op_name == "RFFT") {
      output_shape_dims[dim] = n / 2 + 1;
    }
  } else {
    if (op_name == "HFFT") {
      output_shape_dims[dim] = (output_shape_dims[dim] - 1) * 2;
    } else if (op_name == "IHFFT" || op_name == "RFFT") {
      output_shape_dims[dim] = output_shape_dims[dim] / 2 + 1;
    }
  }

  out_desc.SetShape(ge::Shape(output_shape_dims));
  op.UpdateOutputDesc("y", out_desc);
  return GRAPH_SUCCESS;
}

void FFTNGetAttr(size_t x_rank, const std::vector<int64_t> input_shape, std::vector<int64_t> *s_vec,
                 std::vector<int64_t> *dim_vec) {
  std::vector<int64_t> s = *s_vec;
  std::vector<int64_t> dim = *dim_vec;

  if (dim.empty() && !s.empty()) {
    for (size_t i = 0; i < s.size(); i++) {
      (void)dim.emplace_back(x_rank - s.size() + i);
    }
  }
  if (s.empty() && !dim.empty()) {
    for (size_t i = 0; i < dim.size(); i++) {
      (void)s.emplace_back(input_shape[dim[i]]);
    }
  }
  if (s.empty() && dim.empty()) {
    for (size_t i = 0; i < x_rank; i++) {
      (void)dim.emplace_back(i);
      (void)s.emplace_back(input_shape[i]);
    }
  }
}

IMPLEMT_COMMON_INFERFUNC(FFTNBaseInferShape) {
  auto input_desc = op.GetInputDescByName("input");
  auto out_desc = op.GetOutputDescByName("y");
  auto op_name = aicpu::GetOpName(op.GetOpType());

  DataType x_dtype = input_desc.GetDataType();

  static const std::vector<DataType> double_type = {DT_DOUBLE, DT_COMPLEX128};
  static const std::vector<std::string> float_prim = {"HFFT2", "HFFTN", "IRFFT2", "IRFFTN"};
  static const std::vector<std::string> same_shape_prim = {"FFT2", "FFTN", "IFFT2", "IFFTN"};
  static const std::vector<std::string> half_shape_prim = {"IHFFT2", "IHFFTN", "RFFT2", "RFFTN"};
  static const std::vector<std::string> double_shape_prim = {"HFFT2", "HFFTN", "IRFFT2", "IRFFTN"};

  bool is_double_type = std::any_of(double_type.begin(), double_type.end(),
                                    [&x_dtype](const DataType &type_id) { return x_dtype == type_id; });
  bool is_float_prim = std::find(float_prim.begin(), float_prim.end(), op_name) != float_prim.end();
  bool is_half_shape_prim = std::find(half_shape_prim.begin(), half_shape_prim.end(), op_name) != half_shape_prim.end();
  bool is_double_shape_prim =
    std::find(double_shape_prim.begin(), double_shape_prim.end(), op_name) != double_shape_prim.end();

  DataType y_dtype = FFTGetType(is_double_type, is_float_prim);
  out_desc.SetDataType(y_dtype);

  bool unknown_rank_shape = IsUnknownRankShape(input_desc.GetShape());
  if (unknown_rank_shape) {
    out_desc.SetShape(ge::Shape(UNKNOWN_RANK));
    OP_LOGD(TbeGetName(op).c_str(), "output shape:%s", to_string(out_desc.GetShape()).c_str());
    op.UpdateOutputDesc("y", out_desc);
    return GRAPH_SUCCESS;
  }

  size_t x_rank = input_desc.GetShape().GetDimNum();
  auto input_shape_dims = input_desc.GetShape().GetDims();
  vector<int64_t> output_shape_dims(input_shape_dims.begin(), input_shape_dims.end());
  const vector<string> depend_names = {"n", "dim"};
  PREPARE_DYNAMIC_SHAPE(depend_names);

  // infer output shape based on 'n' and 'dim'
  Tensor s_tensor;
  Tensor dim_tensor;
  std::vector<int64_t> s_vec;
  std::vector<int64_t> dim_vec;
  if (op.GetInputConstData("s", s_tensor) == GRAPH_SUCCESS) {
    DataType dtype = op.GetInputDescByName("s").GetDataType();
    GetConstValue(op, s_tensor, dtype, s_vec);
    if (op.GetInputConstData("dim", dim_tensor) == GRAPH_SUCCESS) {
      DataType dim_dtype = op.GetInputDescByName("dim").GetDataType();
      GetConstValue(op, dim_tensor, dim_dtype, dim_vec);
      for (size_t i = 0; i < dim_vec.size(); i++) {
        dim_vec[i] = dim_vec[i] < 0 ? static_cast<int64_t>(x_rank) + dim_vec[i] : dim_vec[i];
      }
    }
  }

  FFTNGetAttr(x_rank, output_shape_dims, &s_vec, &dim_vec);

  if (is_double_shape_prim && !s_vec.size()) {
    output_shape_dims[dim_vec.back()] = (output_shape_dims[dim_vec.back()] - 1) * 2;
  }
  if (is_half_shape_prim && !s_vec.size()) {
    output_shape_dims[dim_vec.back()] = output_shape_dims[dim_vec.back()] / 2 + 1;
  }
  if (is_half_shape_prim && s_vec.size()) {
    output_shape_dims[dim_vec.back()] = s_vec.back() / 2 + 1;
  }
  for (size_t i = 0; i < s_vec.size(); i++) {
    output_shape_dims[dim_vec[i]] = s_vec[i];
  }

  out_desc.SetShape(ge::Shape(output_shape_dims));
  op.UpdateOutputDesc("y", out_desc);
  return GRAPH_SUCCESS;
}

IMPLEMT_COMMON_INFERFUNC(FFTShiftInferShape) {
  TensorDesc out_desc = op.GetOutputDescByName("input");
  out_desc.SetDataType(op.GetInputDescByName("input").GetDataType());
  out_desc.SetShape(op.GetInputDescByName("input").GetShape());
  if (op.UpdateOutputDesc("y", out_desc) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "Failed to update output desc.");
    return GRAPH_FAILED;
  }
  return GRAPH_SUCCESS;
}

IMPLEMT_COMMON_INFERFUNC(FFTShapeCopyInferShape) {
  TensorDesc input_desc = op.GetInputDescByName("input");
  TensorDesc out_desc = op.GetOutputDescByName("y");

  Tensor shape_tensor;
  Shape output_shape;
  if (op.GetInputConstData("shape", shape_tensor) == GRAPH_SUCCESS) {
    MakeShapeFromShapeTensor(shape_tensor, output_shape, op);
  } else {
    output_shape = Shape({UNKNOWN_RANK});
  }
  out_desc.SetDataType(input_desc.GetDataType());
  out_desc.SetShape(output_shape);
  if (op.UpdateOutputDesc("y", out_desc) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "Failed to update output desc.");
    return GRAPH_FAILED;
  }
  return GRAPH_SUCCESS;
}

CUST_COMMON_INFER_FUNC_REG(FFTShapeCopy, FFTShapeCopyInferShape);

CUST_COMMON_INFER_FUNC_REG(FFTShift, FFTShiftInferShape);
CUST_COMMON_INFER_FUNC_REG(IFFTShift, FFTShiftInferShape);
CUST_COMMON_INFER_FUNC_REG(IRFFTDouble, FFTShiftInferShape);

CUST_COMMON_INFER_FUNC_REG(FFT, FFTBaseInferShape);
CUST_COMMON_INFER_FUNC_REG(IFFT, FFTBaseInferShape);

CUST_COMMON_INFER_FUNC_REG(RFFT, FFTBaseInferShape);
CUST_COMMON_INFER_FUNC_REG(IRFFT, FFTBaseInferShape);

// CUST_COMMON_INFER_FUNC_REG(HFFT, FFTBaseInferShape);
// CUST_COMMON_INFER_FUNC_REG(IHFFT, FFTBaseInferShape);

CUST_COMMON_INFER_FUNC_REG(FFT2, FFTNBaseInferShape);
CUST_COMMON_INFER_FUNC_REG(FFTN, FFTNBaseInferShape);
CUST_COMMON_INFER_FUNC_REG(IFFT2, FFTNBaseInferShape);
CUST_COMMON_INFER_FUNC_REG(IFFTN, FFTNBaseInferShape);

// CUST_COMMON_INFER_FUNC_REG(HFFT2, FFTNBaseInferShape);
// CUST_COMMON_INFER_FUNC_REG(HFFTN, FFTNBaseInferShape);
// CUST_COMMON_INFER_FUNC_REG(IHFFT2, FFTNBaseInferShape);
// CUST_COMMON_INFER_FUNC_REG(IHFFTN, FFTNBaseInferShape);

// CUST_COMMON_INFER_FUNC_REG(RFFT2, FFTNBaseInferShape);
// CUST_COMMON_INFER_FUNC_REG(RFFTN, FFTNBaseInferShape);
// CUST_COMMON_INFER_FUNC_REG(IRFFT2, FFTNBaseInferShape);
// CUST_COMMON_INFER_FUNC_REG(IRFFTN, FFTNBaseInferShape);
}  // namespace ge
