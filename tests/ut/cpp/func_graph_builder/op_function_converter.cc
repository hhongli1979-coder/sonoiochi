/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "gtest/gtest.h"
#include "mockcpp/mockcpp.hpp"
#include "common/mockcpp.h"
#include "pynative/common.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_def.h"
#include "pynative/forward/pyboost/converter.h"
#include "pynative/utils/pynative_utils.h"
#include "ir/tensor.h"
#include "ir/tensor_new.h"
#include "include/utils/tensor_py.h"

namespace mindspore {
namespace pynative {
class FuncPyBoostConverterTest : public PyCommon {};

/// Feature: Test Pyboost Converter.
/// Description: Test ToBasicInt for pyboost input converter.
/// Expectation: ToBasicInt will throw exception when input is invalid.
TEST_F(FuncPyBoostConverterTest, ToBasicInt_TypeCastError) {
  py::gil_scoped_acquire gil;
  Converter converter(&ops::gSin);

  py::list list;
  list.append(py::str("invalid"));
  converter.Parse(list.ptr());

  EXPECT_THROW({
    converter.ToBasicInt(list.ptr(), kIndex0);
  }, std::exception);
}


/// Feature: Test Pyboost Converter.
/// Description: Test FuncToBasicIntOptionalTest for pyboost input converter.
/// Expectation: FuncToBasicIntOptionalTest success.
TEST_F(FuncPyBoostConverterTest, FuncToBasicIntOptionalTest) {
  std::cout << "FuncPyBoostConverterTest.FuncToBasicIntOptionalTest enter." << std::endl;
  
  Converter converter(&ops::gTriu);
  std::cout << "FuncPyBoostConverterTest.FuncToBasicIntOptionalTest 1." << std::endl;

  auto x_obj = py::none();
  std::cout << "FuncPyBoostConverterTest.FuncToBasicIntOptionalTest 2." << std::endl;
  py::module mod = python_adapter::GetPyModule("mindspore.common");
  std::cout << "FuncPyBoostConverterTest.FuncToBasicIntOptionalTest 3." << std::endl;

  mod.release();  // 尝试手动释放
  x_obj.release();
  std::cout << "FuncPyBoostConverterTest.FuncToBasicIntOptionalTest 4." << std::endl;

  // // auto y_obj = NewPyTensor(tensor::from_scalar(1));
  // auto y_obj = NewPyTensor();
  // // py::module mod = python_adapter::GetPyModule("mindspore.common");
  // // auto y_obj = python_adapter::CallPyModFn(mod, "Tensor", 1);
  // // auto y_obj = py::none();

  // py::list list;
  // list.append(x_obj);
  // list.append(y_obj);
  // converter.Parse(list.ptr());

  // auto x_out = converter.ToBasicIntOptional(list.ptr(), kIndex0);
  // auto y_out = converter.ToBasicIntOptional(list.ptr(), kIndex1);

  // ASSERT_EQ(x_out.has_value(), false);
  // ASSERT_EQ(y_out.value(), 1);
  // // ASSERT_EQ(y_out.has_value(), false);
}

}  // namespace pynative
}  // namespace mindspore