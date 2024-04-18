/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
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

namespace ge {
// --------------------------- FFTBase --------------------------
IMPLEMT_COMMON_INFERFUNC(FFTBaseInferShape) {
  auto input_desc = op.GetInputDescByName("input");
  auto out_desc = op.GetOutputDescByName("y");

  DataType x_dtype = input_desc.GetDataType();
  DataType y_dtype;
  if (x_dtype == DT_DOUBLE || x_dtype == DT_COMPLEX128) {
    y_dtype = DT_COMPLEX128;
  } else {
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
  Tensor n_data;
  if (op.GetInputConstData("n", n_data) == GRAPH_SUCCESS) {
    DataType dtype = op.GetInputDescByName("n").GetDataType();
    std::vector<int64_t> const_vec;
    GetConstValue(op, n_data, dtype, const_vec);
    int64_t n = const_vec[0];
    Tensor dim_data;
    op.GetInputConstData("dim", dim_data);

    DataType dim_dtype = op.GetInputDescByName("dim").GetDataType();
    std::vector<int64_t> const_vec_dim;
    GetConstValue(op, dim_data, dim_dtype, const_vec_dim);
    int64_t dim = const_vec_dim[0];
    dim = dim < 0 ? static_cast<int64_t>(x_rank) + dim : dim;
    output_shape_dims[dim] = n;
  }

  out_desc.SetShape(ge::Shape(output_shape_dims));
  op.UpdateOutputDesc("y", out_desc);
  return GRAPH_SUCCESS;
}

CUST_COMMON_INFER_FUNC_REG(FFT, FFTBaseInferShape);
CUST_COMMON_INFER_FUNC_REG(IFFT, FFTBaseInferShape);

// --------------------------- FFTNBase --------------------------
IMPLEMT_COMMON_INFERFUNC(FFTNBaseInferShape) {
  auto input_desc = op.GetInputDescByName("input");
  auto out_desc = op.GetOutputDescByName("y");

  DataType x_dtype = input_desc.GetDataType();
  DataType y_dtype;
  if (x_dtype == DT_DOUBLE || x_dtype == DT_COMPLEX128) {
    y_dtype = DT_COMPLEX128;
  } else {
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
  if (op.GetInputConstData("s", s_tensor) == GRAPH_SUCCESS) {
    DataType dtype = op.GetInputDescByName("s").GetDataType();
    std::vector<int64_t> s_vec;
    GetConstValue(op, s_tensor, dtype, s_vec);

    Tensor dim_tensor;
    std::vector<int64_t> dim_vec;
    if (op.GetInputConstData("dim", dim_tensor) == GRAPH_SUCCESS) {
      DataType dim_dtype = op.GetInputDescByName("dim").GetDataType();
      GetConstValue(op, dim_tensor, dim_dtype, dim_vec);
      for (size_t i = 0; i < dim_vec.size(); i++) {
        dim_vec[i] = dim_vec[i] < 0 ? static_cast<int64_t>(x_rank) + dim_vec[i] : dim_vec[i];
      }
    } else {
      for (size_t i = 0; i < s_vec.size(); i++) {
        (void)dim_vec.emplace_back(x_rank - s_vec.size() + i);
      }
    }
    for (size_t i = 0; i < s_vec.size(); i++) {
      output_shape_dims[dim_vec[i]] = s_vec[i];
    }
  }

  out_desc.SetShape(ge::Shape(output_shape_dims));
  op.UpdateOutputDesc("y", out_desc);
  return GRAPH_SUCCESS;
}
CUST_COMMON_INFER_FUNC_REG(FFT2, FFTNBaseInferShape);
CUST_COMMON_INFER_FUNC_REG(FFTN, FFTNBaseInferShape);
CUST_COMMON_INFER_FUNC_REG(IFFT2, FFTNBaseInferShape);
CUST_COMMON_INFER_FUNC_REG(IFFTN, FFTNBaseInferShape);

// --------------------------- FFTShapeCopy --------------------------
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

// --------------------------- FFTShapeCopy --------------------------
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

CUST_COMMON_INFER_FUNC_REG(FFTShift, FFTShiftInferShape);
CUST_COMMON_INFER_FUNC_REG(IFFTShift, FFTShiftInferShape);

static graphStatus IRFFTInferShapeCommon(Operator &op, int64_t n, int64_t dim, bool unknown_n) {
  if (!unknown_n && n <= 0) {
    std::string err_msg = GetAttrValueErrMsg("irfft n", std::to_string(n), ConcatString("n > 0"));
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op), err_msg);
    return GRAPH_FAILED;
  }
  const int kRealFFTSideNum = 2;
  auto input_desc = op.GetInputDescByName("input");
  auto out_desc = op.GetOutputDescByName("y");

  DataType x_dtype = input_desc.GetDataType();
  DataType y_dtype;
  if (x_dtype == DT_DOUBLE || x_dtype == DT_COMPLEX128) {
    y_dtype = DT_DOUBLE;
  } else {
    y_dtype = DT_FLOAT;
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
  dim = dim < 0 ? static_cast<int64_t>(x_rank) + dim : dim;
  vector<int64_t> output_shape_dims(input_shape_dims.begin(), input_shape_dims.end());
  if (unknown_n) {
    if (input_shape_dims[dim] != UNKNOWN_DIM) {
      output_shape_dims[dim] = kRealFFTSideNum * (output_shape_dims[dim] - 1);
    }
  } else {
    output_shape_dims[dim] = n;
  }

  out_desc.SetShape(ge::Shape(output_shape_dims));
  OP_LOGD(TbeGetName(op).c_str(), "output shape:%s", to_string(out_desc.GetShape()).c_str());
  op.UpdateOutputDesc("y", out_desc);

  return GRAPH_SUCCESS;
}

// --------------------------- IRFFT --------------------------

IMPLEMT_COMMON_INFERFUNC(IRFFTInferShape) {
  const vector<string> depend_names = {"n", "dim"};
  PREPARE_DYNAMIC_SHAPE(depend_names);

  // infer output shape based on 'n' and 'dim'
  Tensor n_data;
  bool is_unknown_n{true};
  if (op.GetInputConstData("n", n_data) == GRAPH_SUCCESS) {
    is_unknown_n = false;
  }
  OP_LOGD(TbeGetName(op), "irfft n is unknown[%s].", is_unknown_n ? "true" : "false");
  int64_t n = 0;
  if (!is_unknown_n) {
    DataType dtype = op.GetInputDescByName("n").GetDataType();
    std::vector<int64_t> const_vec;
    if (!GetConstValue(op, n_data, dtype, const_vec)) {
      is_unknown_n = true;
      OP_LOGW(TbeGetName(op), "Get irfft n value failed.");
    } else {
      n = const_vec[0];
    }
  }
  Tensor dim_data;
  bool is_unknown_axis{true};
  if (op.GetInputConstData("dim", dim_data) == GRAPH_SUCCESS) {
    is_unknown_axis = false;
  }
  OP_LOGD(TbeGetName(op), "irfft axis is unknown[%s].", is_unknown_axis ? "true" : "false");
  int64_t dim = -1;
  if (!is_unknown_axis) {
    DataType dim_dtype = op.GetInputDescByName("dim").GetDataType();
    std::vector<int64_t> const_vec_dim;
    if (!GetConstValue(op, dim_data, dim_dtype, const_vec_dim)) {
      OP_LOGW(TbeGetName(op), "Get rfft dim value failed.");
    } else {
      dim = const_vec_dim[0];
    }
  }

  return IRFFTInferShapeCommon(op, n, dim, is_unknown_n);
}
CUST_COMMON_INFER_FUNC_REG(IRFFT, IRFFTInferShape);

// --------------------------- IRFFTGrad --------------------------
IMPLEMT_COMMON_INFERFUNC(IRFFTGradInferShape) {
  DataType x_dtype = op.GetInputDescByName("input1").GetDataType();
  DataType y_dtype;
  if (x_dtype == DT_DOUBLE || x_dtype == DT_COMPLEX128) {
    y_dtype = DT_COMPLEX128;
  } else {
    y_dtype = DT_COMPLEX64;
  }
  TensorDesc out_desc = op.GetOutputDescByName("y");
  out_desc.SetDataType(y_dtype);
  out_desc.SetShape(op.GetInputDescByName("input2").GetShape());

  if (op.UpdateOutputDesc("y", out_desc) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "Failed to update output desc.");
    return GRAPH_FAILED;
  }
  return GRAPH_SUCCESS;
}
CUST_COMMON_INFER_FUNC_REG(IRFFTGrad, IRFFTGradInferShape);

static graphStatus RFFTInferShapeCommon(Operator &op, int64_t n, int64_t dim, bool unknown_n) {
  if (!unknown_n && n <= 0) {
    std::string err_msg = GetAttrValueErrMsg("rfft n", std::to_string(n), ConcatString("n > 0"));
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op), err_msg);
    return GRAPH_FAILED;
  }
  const int kRealFFTSideNum = 2;
  auto input_desc = op.GetInputDescByName("input");
  auto out_desc = op.GetOutputDescByName("y");

  DataType x_dtype = input_desc.GetDataType();
  DataType y_dtype;
  if (x_dtype == DT_DOUBLE) {
    y_dtype = DT_COMPLEX128;
  } else {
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
  dim = dim < 0 ? static_cast<int64_t>(x_rank) + dim : dim;
  vector<int64_t> output_shape_dims(input_shape_dims.begin(), input_shape_dims.end());
  if (unknown_n) {
    if (input_shape_dims[dim] != UNKNOWN_DIM) {
      output_shape_dims[dim] = output_shape_dims[dim] / kRealFFTSideNum + 1;
    }
  } else {
    output_shape_dims[dim] = n / kRealFFTSideNum + 1;
  }

  out_desc.SetShape(ge::Shape(output_shape_dims));
  OP_LOGD(TbeGetName(op).c_str(), "output shape:%s", to_string(out_desc.GetShape()).c_str());
  op.UpdateOutputDesc("y", out_desc);

  return GRAPH_SUCCESS;
}

// --------------------------- RFFT --------------------------
IMPLEMT_COMMON_INFERFUNC(RFFTInferShape) {
  const vector<string> depend_names = {"n", "dim"};
  PREPARE_DYNAMIC_SHAPE(depend_names);

  // infer output shape based on 'n' and 'dim'
  Tensor n_data;
  bool is_unknown_n{true};
  if (op.GetInputConstData("n", n_data) == GRAPH_SUCCESS) {
    is_unknown_n = false;
  }
  OP_LOGD(TbeGetName(op), "rfft n is unknown[%s].", is_unknown_n ? "true" : "false");
  int64_t n = 0;
  if (!is_unknown_n) {
    DataType dtype = op.GetInputDescByName("n").GetDataType();
    std::vector<int64_t> const_vec;
    if (!GetConstValue(op, n_data, dtype, const_vec)) {
      is_unknown_n = true;
      OP_LOGW(TbeGetName(op), "Get rfft n value failed.");
    } else {
      n = const_vec[0];
    }
  }
  Tensor dim_data;
  bool is_unknown_axis{true};
  if (op.GetInputConstData("dim", dim_data) == GRAPH_SUCCESS) {
    is_unknown_axis = false;
  }
  OP_LOGD(TbeGetName(op), "rfft axis is unknown[%s].", is_unknown_axis ? "true" : "false");
  int64_t dim = -1;
  if (!is_unknown_axis) {
    DataType dim_dtype = op.GetInputDescByName("dim").GetDataType();
    std::vector<int64_t> const_vec_dim;
    if (!GetConstValue(op, dim_data, dim_dtype, const_vec_dim)) {
      OP_LOGW(TbeGetName(op), "Get rfft dim value failed.");
    } else {
      dim = const_vec_dim[0];
    }
  }

  return RFFTInferShapeCommon(op, n, dim, is_unknown_n);
}
CUST_COMMON_INFER_FUNC_REG(RFFT, RFFTInferShape);

// --------------------------- RFFTGrad --------------------------
IMPLEMT_COMMON_INFERFUNC(RFFTGradInferShape) {
  DataType x_dtype = op.GetInputDescByName("input1").GetDataType();
  DataType y_dtype;
  if (x_dtype == DT_DOUBLE || x_dtype == DT_COMPLEX128) {
    y_dtype = DT_COMPLEX128;
  } else {
    y_dtype = DT_COMPLEX64;
  }
  TensorDesc out_desc = op.GetOutputDescByName("y");
  out_desc.SetDataType(y_dtype);
  out_desc.SetShape(op.GetInputDescByName("input2").GetShape());

  if (op.UpdateOutputDesc("y", out_desc) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "Failed to update output desc.");
    return GRAPH_FAILED;
  }
  return GRAPH_SUCCESS;
}
CUST_COMMON_INFER_FUNC_REG(RFFTGrad, RFFTGradInferShape);
}  // namespace ge