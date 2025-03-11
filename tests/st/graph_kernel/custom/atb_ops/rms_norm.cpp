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

const static int RMSNORM_LAYERTYPE = 1;
// const static int SAVE_X = 0;
// const static int SAVE_RSTD = 1;
// const static int SAVE_GAMMA = 2;
// const static int N = 32;

ShapeVector InferShapeRmsNorm(const ShapeVector &self, const ShapeVector &gamma) {
  int64_t rstd_dim = self.size();
  rstd_dim -= gamma.size();
  // TORCH_CHECK(rstd_dim >= 0,
  //             "RmsNorm intensor gamma dim error,gamma's dim should not greater than x's dim");
  ShapeVector ret;
  for (size_t i = 0; i < self.size(); i++) {
    if (i < rstd_dim) {
      ret.emplace_back(self[i]);
    } else {
      ret.emplace_back(1);
    }
  }
  return ret;
}

BaseTensorPtr npu_rms_norm(const BaseTensorPtr &x, const BaseTensorPtr &gamma, float epsilon) {
  auto tensor_rstd_shape = InferShapeRmsNorm(x->shape(), gamma->shape());
  // at::Tensor tensor_rstd = at::empty(at::IntArrayRef(tensor_rstd_shape),
  //                                    x.options().dtype(at::ScalarType::Float));
  BaseTensorPtr tensor_rstd = std::make_shared<BaseTensor>(mindspore::kNumberTypeFloat32, tensor_rstd_shape);
  // at::Tensor tensor_y = at::empty(x.sizes(), x.options());
  BaseTensorPtr tensor_y = std::make_shared<BaseTensor>(x->data_type(), x->shape());

  atb::infer::RmsNormParam param;
  param.layerType = (atb::infer::RmsNormParam::RmsNormType)RMSNORM_LAYERTYPE;
  param.normParam.epsilon = epsilon;
  param.normParam.rstd = true;

  // ParamSetter paramsetter;
  // paramsetter.Input(x).Input(gamma).Output(tensor_y).Output(tensor_rstd);
  atb::Operation *op = nullptr;
  auto st = atb::CreateOperation(ropeparam, &op);
  CHECK_ATB_RET(op, st, CreateOperation);
  MsRunAtbOp(op, {x, gamma}, {tensor_y, tensor_rstd});
  return tensor_y;
}

PYBIND11_MODULE(MS_EXTENSION_NAME, m) {
  m.def("npu_rms_norm", &npu_rms_norm, "RmsNorm", pybind11::arg("x"), pybind11::arg("gamma"), pybind11::arg("epsilon"));
}
