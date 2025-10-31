/**
 * Copyright 2020-2022 Huawei Technologies Co., Ltd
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
#include <iostream>
#include <memory>
#include <vector>
#include <string>

#include "common/common_test.h"
#include "common/py_func_graph_fetcher.h"

#include "include/securec.h"
#include "ir/tensor.h"
#include "ir/tensor_new.h"
#include "frontend/ir/tensor_py.h"

using mindspore::tensor::TensorPybind;

namespace mindspore {
namespace tensor {

// class TestTensor : public UT::Common {
//  public:
//   TestTensor() {}
//   virtual void SetUp() { UT::InitPythonPath(); }
// };


// TEST_F(TestTensor, TensorPyCast) {
//   std::vector<int64_t> shape{2, 3, 4, 5};
//   auto tensor = tensor::from_spec(kNumberTypeFloat32, shape, device::DeviceType::kCPU);
//   PyObject *tensor_py = TensorPythonInit(tensor);
//   py::object tensor_obj = py::reinterpret_borrow<py::object>(tensor_py);
//   py::tuple py_tuple = py::make_tuple(tensor_obj);
//   auto shape1 = ConvertToTensor(py_tuple[0])->shape();
//   const py::tuple &t = py_tuple;
//   auto shape2 = ConvertToTensor(t[0])->shape();
//   ASSERT_EQ(shape, shape1);
//   ASSERT_EQ(shape, shape2);
// }

}  // namespace tensor
}  // namespace mindspore


