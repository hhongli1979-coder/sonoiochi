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
#include "cpu_kernel/utils/fft_helper.h"

namespace ge {
IMPLEMT_COMMON_INFERFUNC(FFTNBaseInferShape) {
  auto input_desc = op.GetInputDescByName("input");
  auto out_desc = op.GetOutputDescByName("y");
  auto op_name = aicpu::GetOpName(op.GetOpType());

  DataType x_dtype = input_desc.GetDataType();
  DataType y_dtype;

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

  if (!dim_vec.size() && s_vec.size()) {
    for (size_t i = 0; i < s_vec.size(); i++) {
      (void)dim_vec.emplace_back(x_rank - s_vec.size() + i);
    }
  }
  if (!s_vec.size() && dim_vec.size()) {
    for (size_t i = 0; i < dim_vec.size(); i++) {
      (void)s_vec.emplace_back(input_shape_dims[dim_vec[i]]);
    }
  }
  if (!s_vec.size() && !dim_vec.size()) {
    for (size_t i = 0; i < x_rank; i++) {
      (void)dim_vec.emplace_back(i);
      (void)s_vec.emplace_back(input_shape_dims[i]);
    }
  }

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
CUST_COMMON_INFER_FUNC_REG(FFT2, FFTNBaseInferShape);
CUST_COMMON_INFER_FUNC_REG(FFTN, FFTNBaseInferShape);
CUST_COMMON_INFER_FUNC_REG(IFFT2, FFTNBaseInferShape);
CUST_COMMON_INFER_FUNC_REG(IFFTN, FFTNBaseInferShape);

CUST_COMMON_INFER_FUNC_REG(HFFT2, FFTNBaseInferShape);
CUST_COMMON_INFER_FUNC_REG(HFFTN, FFTNBaseInferShape);
CUST_COMMON_INFER_FUNC_REG(IHFFT2, FFTNBaseInferShape);
CUST_COMMON_INFER_FUNC_REG(IHFFTN, FFTNBaseInferShape);

CUST_COMMON_INFER_FUNC_REG(RFFT2, FFTNBaseInferShape);
CUST_COMMON_INFER_FUNC_REG(RFFTN, FFTNBaseInferShape);
CUST_COMMON_INFER_FUNC_REG(IRFFT2, FFTNBaseInferShape);
CUST_COMMON_INFER_FUNC_REG(IRFFTN, FFTNBaseInferShape);
}  // namespace ge
