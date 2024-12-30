/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#include "common/common_test.h"
#include "pybind11/pybind11.h"
#include "pipeline/jit/pi/graph_guard/guard_utils.h"

#include "common/common_test.h"
#include "frontend/operator/ops.h"
#include "include/common/utils/python_adapter.h"
#include "ir/value.h"
#include "mindspore/ops/op_def/arithmetic_ops.h"
#include "mindspore/ops/op_def/array_ops.h"
#include "mindspore/ops/op_def/comparison_ops.h"
#include "mindspore/ops/op_def/conv_pool_ops.h"
#include "mindspore/ops/op_def/framework_ops.h"
#include "mindspore/ops/op_def/image_ops.h"
#include "mindspore/ops/op_def/nn_optimizer_ops.h"
#include "mindspore/ops/op_def/sequence_ops.h"
#include "mindspore/ops/op_def/structure_ops.h"
#include "pipeline/jit/ps/parse/parse_base.h"
#include "pybind_api/ir/primitive_py.h"
#include "include/common/utils/stub_tensor.h"

namespace mindspore {
namespace pijit {

class TestGuard : public UT::Common {
 public:
  TestGuard() = default;
  virtual ~TestGuard() = default;

  static void SetUpTestCase() {
    if (Py_IsInitialized() == 0) {
      Py_Initialize();
    }
    m_ = pybind11::module::import("mindspore");
  }

  static void TearDownTestCase() {}

  void SetUp() override {}
  void TearDown() override {}

 protected:
  inline static pybind11::module m_;
};

/// Feature: test guard scalar.
/// Description: test guard structure and interface.
/// Expectation: all interface work normally and can not throw exception.
TEST_F(TestGuard, test_guard_scalar) {
  std::vector<py::object> group1 = {py::int_(1), py::float_(1.0), py::bool_(true)};
  std::vector<py::object> group2 = {py::int_(2), py::float_(2.0), py::bool_(false)};
  for (size_t idx = 0; idx < group1.size(); ++idx) {
    TracePtr trace = std::make_shared<RootTrace>(group1[idx].ptr(), TraceType::Local);
    GuardItemPtr item = GuardEqual(trace);
    EXPECT_EQ(item->Check(group1[idx].ptr()), true);
    EXPECT_EQ(item->Check(group2[idx].ptr()), false);
  }
}

/// Feature: test guard composite.
/// Description: test guard structure and interface.
/// Expectation: all interface work normally and can not throw exception.
TEST_F(TestGuard, test_guard_composite) {
  std::vector<py::object> group1 = {py::slice(1, 3, 1),
                                    py::reinterpret_steal<py::object>(PyComplex_FromDoubles(1.0, 2.0))};
  std::vector<py::object> group2 = {py::slice(1, 7, 1),
                                    py::reinterpret_steal<py::object>(PyComplex_FromDoubles(2.0, 2.0))};
  for (size_t idx = 0; idx < group1.size(); ++idx) {
    TracePtr trace = std::make_shared<RootTrace>(group1[idx].ptr(), TraceType::Local);
    GuardItemPtr item = GuardEqual(trace);
    EXPECT_EQ(item->Check(group1[idx].ptr()), true);
    EXPECT_EQ(item->Check(group2[idx].ptr()), false);
  }
}

/// Feature: test guard buffer.
/// Description: test guard structure and interface.
/// Expectation: all interface work normally and can not throw exception.
TEST_F(TestGuard, test_guard_buffer) {
  std::vector<int64_t> dimensions = {1, 1};
  py::array data1 = py::array_t<int8_t, py::array::c_style>(dimensions);
  py::array data2 = py::array_t<int8_t, py::array::c_style>(dimensions);
  uint8_t *data_buf1 = reinterpret_cast<uint8_t *>(data1.request(true).ptr);
  uint8_t *data_buf2 = reinterpret_cast<uint8_t *>(data2.request(true).ptr);
  data_buf1[0] = 1;
  data_buf2[0] = 2;
  std::vector<py::object> group1 = {py::str("today"), py::bytes(std::string("today")), data1};
  std::vector<py::object> group2 = {py::str("tomorrow"), py::bytes(std::string("tomorrow")), data2};
  for (size_t idx = 0; idx < group1.size(); ++idx) {
    TracePtr trace = std::make_shared<RootTrace>(group1[idx].ptr(), TraceType::Local);
    GuardItemPtr item = GuardEqual(trace);
    EXPECT_EQ(item->Check(group1[idx].ptr()), true);
    EXPECT_EQ(item->Check(group2[idx].ptr()), false);
  }
}

/// Feature: test guard container.
/// Description: test guard structure and interface.
/// Expectation: all interface work normally and can not throw exception.
TEST_F(TestGuard, test_guard_container) {
  py::list list1, list2, list3;
  list1.append(py::int_(1));
  list1.append(py::float_(2.0));
  list1.append(py::str("today"));
  list2.append(py::int_(1));
  list2.append(py::float_(2.0));
  list3.append(py::int_(1));
  list3.append(py::float_(2.0));
  list3.append(py::str("tomorrow"));
  py::tuple tuple1, tuple2, tuple3;
  tuple1 = py::cast<py::list>(list1);
  tuple2 = py::cast<py::list>(list2);
  tuple3 = py::cast<py::list>(list3);
  py::dict dict1, dict2, dict3;
  dict1[py::str("today")] = py::int_(1);
  dict1[py::str("tomorrow")] = list1;
  dict2[py::str("today")] = py::int_(1);
  dict3[py::str("today")] = py::int_(1);
  dict3[py::str("tomorrow")] = list2;
  py::object dict_key1, dict_key2, dict_value1, dict_value2, dict_item1, dict_item2;
  dict_key1 = dict1.attr("keys")();
  dict_key2 = dict2.attr("keys")();
  dict_value1 = dict1.attr("values")();
  dict_value2 = dict2.attr("values")();
  dict_item1 = dict1.attr("items")();
  dict_item2 = dict2.attr("items")();
  std::vector<py::object> group1 = {list1, list2, tuple1, tuple2, dict1, dict2, dict_key1, dict_value1, dict_item1};
  std::vector<py::object> group2 = {list2, list3, tuple2, tuple3, dict2, dict3, dict_key2, dict_value2, dict_item2};
  for (size_t idx = 0; idx < group1.size(); ++idx) {
    TracePtr trace = std::make_shared<RootTrace>(group1[idx].ptr(), TraceType::Local);
    GuardItemPtr item = GuardEqual(trace);
    EXPECT_EQ(item->Check(group1[idx].ptr()), true);
    EXPECT_EQ(item->Check(group2[idx].ptr()), false);
  }
}

/// Feature: test guard type.
/// Description: test guard structure and interface.
/// Expectation: all interface work normally and can not throw exception.
TEST_F(TestGuard, test_guard_type) {
  std::vector<PyObject *> group1 = {
    (PyObject *)Py_TYPE(py::int_(1).ptr()),
  };
  std::vector<PyObject *> group2 = {
    (PyObject *)Py_TYPE(py::float_(1.0).ptr()),
  };
  for (size_t idx = 0; idx < group1.size(); ++idx) {
    TracePtr trace = std::make_shared<RootTrace>(group1[idx], TraceType::Local);
    GuardItemPtr item = GuardEqual(trace);
    EXPECT_EQ(item->Check(group1[idx]), true);
    EXPECT_EQ(item->Check(group2[idx]), false);
  }
}

/// Feature: test guard function.
/// Description: test guard structure and interface.
/// Expectation: all interface work normally and can not throw exception.
TEST_F(TestGuard, test_guard_function) {
  py::object f1 = m_.attr("jit");
  py::object f2 = m_.attr("ms_function");
  py::object m1 = m_.attr("Tensor").attr("__init__");
  py::object m2 = m_.attr("Tensor").attr("__str__");
  py::object i1 = m_.attr("_c_expression").attr("update_pijit_default_config");
  py::object i2 = m_.attr("_c_expression").attr("get_code_extra");
  std::vector<py::object> group1 = {f1, m1, i1};
  std::vector<py::object> group2 = {f2, m2, i2};
  for (size_t idx = 0; idx < group1.size(); ++idx) {
    TracePtr trace = std::make_shared<RootTrace>(group1[idx].ptr(), TraceType::Local);
    GuardItemPtr item = GuardEqual(trace);
    EXPECT_EQ(item->Check(group1[idx].ptr()), true);
    EXPECT_EQ(item->Check(group2[idx].ptr()), false);
  }
}

/// Feature: test guard mindspore type.
/// Description: test guard structure and interface.
/// Expectation: all interface work normally and can not throw exception.
TEST_F(TestGuard, test_guard_mindspore) {
  py::object c1 = m_.attr("nn").attr("Cell")();
  py::object c2 = m_.attr("nn").attr("Cell")();
  py::object p1 = m_.attr("ops").attr("Sub")();
  py::object p2 = m_.attr("ops").attr("Add")();
  py::list l1, l2, l3;
  l1.attr("append")(py::int_(1));
  l1.attr("append")(py::int_(2));
  l2.attr("append")(py::float_(1.0));
  l2.attr("append")(py::float_(2.0));
  l3.attr("append")(py::int_(1));
  l3.attr("append")(py::int_(2));
  l3.attr("append")(py::int_(1));
  py::object t1 = m_.attr("Tensor")(l1);
  py::object t2 = m_.attr("Tensor")(l2);
  py::object t3 = m_.attr("Tensor")(l3);
  py::object s1 = m_.attr("common").attr("_stub_tensor").attr("StubTensor")(py::none(), t1);
  py::object s2 = m_.attr("common").attr("_stub_tensor").attr("StubTensor")(py::none(), t2);
  py::object s3 = m_.attr("common").attr("_stub_tensor").attr("StubTensor")(py::none(), t3);
  // py::object n1 =
  // py::cast(std::make_shared<mindspore::tensor::TensorNode>());//m_.attr("_c_expression").attr("TensorNode")();
  mindspore::stub::StubNodePtr tn1 = std::make_shared<mindspore::stub::TensorNode>();
  mindspore::stub::StubNodePtr tn2 = std::make_shared<mindspore::stub::TensorNode>();
  mindspore::stub::StubNodePtr tn3 = std::make_shared<mindspore::stub::TensorNode>();
  mindspore::tensor::TensorPtr tp1 = py::cast<mindspore::tensor::TensorPtr>(t1);
  mindspore::tensor::TensorPtr tp2 = py::cast<mindspore::tensor::TensorPtr>(t2);
  mindspore::tensor::TensorPtr tp3 = py::cast<mindspore::tensor::TensorPtr>(t3);
  tn1->SetAbstract(tp1->ToAbstract());
  tn2->SetAbstract(tp2->ToAbstract());
  tn3->SetAbstract(tp3->ToAbstract());
  tn1->SetValue(tp1);
  tn2->SetValue(tp2);
  tn3->SetValue(tp3);
  py::object n1 = m_.attr("common").attr("_stub_tensor").attr("StubTensor")(py::cast(tn1));
  py::object n2 = m_.attr("common").attr("_stub_tensor").attr("StubTensor")(py::cast(tn2));
  py::object n3 = m_.attr("common").attr("_stub_tensor").attr("StubTensor")(py::cast(tn3));
  // check different tensor
  std::vector<py::object> group1 = {c1, p1, t1, t1, t2, s1, s1, s2, n1, n1, n2};
  std::vector<py::object> group2 = {c2, p2, t2, t3, t3, s2, s3, s3, n2, n3, n3};
  for (size_t idx = 0; idx < group1.size(); ++idx) {
    TracePtr trace = std::make_shared<RootTrace>(group1[idx].ptr(), TraceType::Local);
    GuardItemPtr item = GuardEqual(trace);
    EXPECT_EQ(item->Check(group1[idx].ptr()), true);
    EXPECT_EQ(item->Check(group2[idx].ptr()), false);
  }
  // check different tensor type
  PyObject *pt1 = (PyObject *)Py_TYPE(t1.ptr());
  PyObject *pt2 = (PyObject *)Py_TYPE(s1.ptr());
  PyObject *pt3 = (PyObject *)Py_TYPE(n1.ptr());
  TracePtr tr1 = std::make_shared<RootTrace>(pt1, TraceType::Local);
  TracePtr tr2 = std::make_shared<RootTrace>(pt2, TraceType::Local);
  TracePtr tr3 = std::make_shared<RootTrace>(pt3, TraceType::Local);
  GuardItemPtr it1 = GuardEqual(tr1);
  GuardItemPtr it2 = GuardEqual(tr2);
  GuardItemPtr it3 = GuardEqual(tr3);
  EXPECT_EQ(it1->Check(pt1), true);
  EXPECT_EQ(it1->Check(pt2), true);
  EXPECT_EQ(it1->Check(pt3), true);
  EXPECT_EQ(it2->Check(pt1), true);
  EXPECT_EQ(it2->Check(pt2), true);
  EXPECT_EQ(it2->Check(pt3), true);
  EXPECT_EQ(it3->Check(pt1), true);
  EXPECT_EQ(it3->Check(pt2), true);
  EXPECT_EQ(it3->Check(pt3), true);
}

}  // namespace pijit
}  // namespace mindspore
