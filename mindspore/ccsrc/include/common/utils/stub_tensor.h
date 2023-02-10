/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_UTILS_STUB_TENSOR_PY_H_
#define MINDSPORE_CCSRC_UTILS_STUB_TENSOR_PY_H_
#include <string>
#include <functional>
#include <memory>
#include <atomic>
#include <utility>
#include <vector>

#include "pybind11/pybind11.h"
#include "base/base.h"
#include "ir/value.h"
#include "ir/tensor.h"
#include "mindapi/base/shape_vector.h"
#include "abstract/abstract_value.h"

namespace mindspore {
namespace stub {
namespace py = pybind11;
constexpr auto PY_ATTR_STUB = "stub";

class COMMON_EXPORT StubNode {
 public:
  enum { TENSOR = 0, CSR_TENSOR, COO_TENSOR, ROW_TENSOR, TUPLE, SCALAR, NOT_SUPPORT };
  StubNode() = default;
  ~StubNode() = default;

  // Api for async update
  void SetAbstract(const abstract::AbstractBasePtr &abs);
  void SetValue(const ValuePtr &val);

  ValuePtr Value();

  // Api for python StubTensor object
  py::object GetValue();
  py::object GetShape();
  py::object GetDtype();

 private:
  abstract::AbstractBasePtr abstract_;
  ValuePtr value_;
  std::atomic<bool> wait_flag_{false};
};
using StubNodePtr = std::shared_ptr<StubNode>;

class COMMON_EXPORT Utils {
 public:
  Utils() = default;
  ~Utils() = default;

  static std::pair<int, py::object> MakeMixedNodes(const abstract::AbstractBasePtr &abs,
                                                   std::vector<StubNodePtr> *stub_list);
  static void ApplyMixedNodesValue(const ValuePtr &value, const std::vector<StubNodePtr> &stub_list);

 private:
  static void ApplyMixedNodesValue(const ValuePtr &value, const std::vector<StubNodePtr> &stub_list, int *index);
};

void COMMON_EXPORT RegPyNativeAsyncStub(const py::module *m);
}  // namespace stub
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_UTILS_STUB_TENSOR_PY_H_
