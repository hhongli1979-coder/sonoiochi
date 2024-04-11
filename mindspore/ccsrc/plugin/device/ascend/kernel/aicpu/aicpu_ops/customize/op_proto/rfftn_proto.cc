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

namespace ge {
//static graphStatus RFFTNInferShapeCommon(Operator &op, std::vector<int64_t> s, std::vector<int64_t> dim, bool unknown_s,
//                                         bool unknown_dim) {
//  const int kRealFFTSideNum = 2;
//  auto input_desc = op.GetInputDescByName("input");
//  auto out_desc = op.GetOutputDescByName("y");
//
//  DataType x_dtype = input_desc.GetDataType();
//  DataType y_dtype;
//  if (x_dtype == DT_DOUBLE) {
//    y_dtype = DT_COMPLEX128;
//  } else {
//    y_dtype = DT_COMPLEX64;
//  }
//  out_desc.SetDataType(y_dtype);
//
//  bool unknown_rank_shape = IsUnknownRankShape(input_desc.GetShape());
//  if (unknown_rank_shape) {
//    out_desc.SetShape(ge::Shape(UNKNOWN_RANK));
//    OP_LOGD(TbeGetName(op).c_str(), "output shape:%s", to_string(out_desc.GetShape()).c_str());
//    op.UpdateOutputDesc("y", out_desc);
//    return GRAPH_SUCCESS;
//  }
//
//  size_t x_rank = input_desc.GetShape().GetDimNum();
//  auto input_shape_dims = input_desc.GetShape().GetDims();
//  vector<int64_t> output_shape_dims(input_shape_dims.begin(), input_shape_dims.end());
//  if (unknown_s) {
//    // if dim is also not given, use all axes to compute
//    if (unknown_dim) {
//      if (output_shape_dims.back() != UNKNOWN_DIM) {
//        output_shape_dims.back() = output_shape_dims.back() / kRealFFTSideNum + 1;
//      }
//    } else {
//      // if s is not given but dim is given, dim[-1] will be input.shape[dim[-1]] / kRealFFTSideNum + 1
//      auto axis = dim.back() < 0 ? dim.back() + x_rank : dim.back();
//      if (output_shape_dims[axis] != UNKNOWN_DIM) {
//        output_shape_dims[axis] = output_shape_dims[axis] / kRealFFTSideNum + 1;
//      }
//    }
//  } else {
//    // if s is known but dim is unknown
//    if (unknown_dim) {
//      (void)dim.clear();
//      for (size_t i = 0; i < s.size(); i++) {
//        (void)dim.emplace_back(x_rank - s.size() + i);
//      }
//    }
//    for (size_t i = 0; i < s.size(); i++) {
//      output_shape_dims[dim[i]] = s[i];
//    }
//    output_shape_dims[dim.back()] = s.back() / kRealFFTSideNum + 1;
//  }
//  out_desc.SetShape(ge::Shape(output_shape_dims));
//  OP_LOGD(TbeGetName(op).c_str(), "output shape:%s", to_string(out_desc.GetShape()).c_str());
//  op.UpdateOutputDesc("y", out_desc);
//
//  return GRAPH_SUCCESS;
//}
//
//IMPLEMT_COMMON_INFERFUNC(RFFTNInferShape) {
//  const vector<string> depend_names = {"s", "dim"};
//  PREPARE_DYNAMIC_SHAPE(depend_names);
//
//  // infer output shape based on 'n' and 'dim'
//  Tensor s_tensor;
//  bool is_unknown_s{true};
//  std::vector<int64_t> s_vec;
//  if (op.GetInputConstData("s", s_tensor) == GRAPH_SUCCESS) {
//    DataType dtype = op.GetInputDescByName("s").GetDataType();
//    GetConstValue(op, s_tensor, dtype, s_vec);
//    is_unknown_s = false;
//  }
//
//  Tensor dim_tensor;
//  bool is_unknown_dim{true};
//  std::vector<int64_t> dim_vec;
//  if (op.GetInputConstData("dim", dim_tensor) == GRAPH_SUCCESS) {
//    DataType dim_dtype = op.GetInputDescByName("dim").GetDataType();
//    GetConstValue(op, dim_tensor, dim_dtype, dim_vec);
//    is_unknown_dim = false;
//  }
//  return RFFTNInferShapeCommon(op, s_vec, dim_vec, is_unknown_s, is_unknown_dim);
//}
//CUST_COMMON_INFER_FUNC_REG(RFFT2, RFFTNInferShape);
//CUST_COMMON_INFER_FUNC_REG(RFFTN, RFFTNInferShape);
}  // namespace ge
