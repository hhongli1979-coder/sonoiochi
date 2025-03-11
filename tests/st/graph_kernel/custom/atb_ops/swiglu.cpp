/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "ms_extension.h"
#include "atb_common.h"

const static int N = 32;
ShapeVector InferSwigluForward(const ShapeVector &x, int32_t dim) {
  ShapeVector out_tensor_shape(x);
  int64_t split_dim = dim;
  if (split_dim < 0) {
    split_dim += x.size();
  }
  // TORCH_CHECK(split_dim >= 0 && split_dim < x.dim(), "Input dim range is invalid");
  const int64_t split_num = 2;
  out_tensor_shape[split_dim] = x[split_dim] / split_num;
  return out_tensor_shape;
}

BaseTensorPtr npu_swiglu(const BaseTensorPtr &x, int32_t dim = -1) {
  auto y = std::make_shared<BaseTensor>(x->data_type(), InferSwigluForward(x->shape(), dim));
  atb::infer::ActivationParam param;
  param.activationType = atb::infer::ActivationType::ACTIVATION_SWIGLU_FORWARD;
  param.dim = dim;

  atb::Operation *op = nullptr;
  auto st = atb::CreateOperation(param, &op);
  CHECK_ATB_RET(op, st, CreateOperation);
  MsRunAtbOp(op, {x}, {y});
  return y;
}

PYBIND11_MODULE(MS_EXTENSION_NAME, m) {
  m.def("npu_swiglu", &npu_swiglu, "swiglu realization", pybind11::arg("x"), pybind11::arg("dim") = -1);
}
