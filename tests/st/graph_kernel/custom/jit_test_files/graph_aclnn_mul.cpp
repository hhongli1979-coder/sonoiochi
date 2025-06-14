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

#include <set>
#include <functional>
#include <optional>
#include "ms_extension/all.h"

namespace ms::graph {
class MulOpRunner : public GraphRunner {
 public:
  explicit MulOpRunner(const std::string &op_name) : GraphRunner(op_name) {}

 protected:
  size_t CalcWorkspace() override {
    GetWorkspaceForResize(kernel_tensor_inputs_[0], kernel_tensor_inputs_[1], kernel_tensor_outputs_[0]);
    return 0;
  }
  void LaunchKernel() override {

  }
};

}  // namespace ms::graph

std::vector<ms::Tensor> npu_mul_impl(const ms::Tensor &x, const ms::Tensor &y) {
  auto out = ms::Tensor(x.data_type(), x.shape());
  auto runner = std::make_shared<ms::graph::MulOpRunner>("aclnnMul");
  //  runner->SetLaunchFunc(LAUNCH_ACLNN_FUNC(aclnnMul, x, y, out));
  runner->Run({x, y}, {out});
  return runner->outputs();
}

MS_PY_MODULE(npu_mul, npu_mul_impl);

PYBIND11_MODULE(MS_EXTENSION_NAME, m) {
  m.def("npu_mul", &npu_mul_impl, "aclnn mul", pybind11::arg("x"), pybind11::arg("y"));
}