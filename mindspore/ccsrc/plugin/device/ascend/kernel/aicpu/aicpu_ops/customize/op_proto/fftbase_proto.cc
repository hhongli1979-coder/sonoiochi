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
IMPLEMT_COMMON_INFERFUNC(FFTBaseInferShape) {
  auto input_desc = op.GetInputDescByName("input");
  auto out_desc = op.GetOutputDescByName("y");
  auto op_name = aicpu::GetOpName(op.GetOpType());

  DataType x_dtype = input_desc.GetDataType();
  DataType y_dtype;

  static const std::vector<std::string> float_prim = {"HFFT", "IRFFT"};
  static const std::vector<DataType> double_type = {DT_DOUBLE, DT_COMPLEX128};

  bool is_double_type = std::any_of(double_type.begin(), double_type.end(),
                                    [&x_dtype](const DataType &type_id) { return x_dtype == type_id; });
  bool is_float_prim = std::find(float_prim.begin(), float_prim.end(), op_name) != float_prim.end();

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
  } else {
    if (op_name == "HFFT") {
      output_shape_dims[dim] = (output_shape_dims[dim] - 1) * 2;
    }
  }

  out_desc.SetShape(ge::Shape(output_shape_dims));
  op.UpdateOutputDesc("y", out_desc);
  return GRAPH_SUCCESS;
}

CUST_COMMON_INFER_FUNC_REG(FFT, FFTBaseInferShape);
CUST_COMMON_INFER_FUNC_REG(IFFT, FFTBaseInferShape);

CUST_COMMON_INFER_FUNC_REG(HFFT, FFTBaseInferShape);
CUST_COMMON_INFER_FUNC_REG(IHFFT, FFTBaseInferShape);
}  // namespace ge
