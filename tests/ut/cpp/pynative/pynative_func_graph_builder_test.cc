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

#include <string>
#include "ir/tensor.h"
#include "frontend/ir/tensor_py.h"
#include "common/common_test.h"
#include "common/py_func_graph_fetcher.h"
#include "frontend/jit/pi/graph_build/func_graph_builder.h"
#include "frontend/jit/pi/graph_capture/abstract_wrapper.h"
#include "mindspore/ccsrc/utils/ir_dump/anf_ir_dump.h"
#include "include/common/utils/convert_utils.h"
#include "mindspore/ops/op_def/arithmetic_ops.h"
#include "mindspore/ops/op_def/other_ops.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_i.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_s.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_t.h"

using mindspore::tensor::Tensor;

// namespace mindspore {
// namespace pijit {
// class TestFuncGraphBuilder : public UT::Common {
//  public:
//   TestFuncGraphBuilder() : get_py_fun_("gtest_input.pipeline.pi.func_graph_builder", true) {}

//   bool CheckEqual(const FuncGraphPtr &fg1, const FuncGraphPtr &fg2) {
//     equiv_graph_.clear();
//     equiv_node_.clear();
//     return Isomorphic(fg1, fg2, &equiv_graph_, &equiv_node_);
//   }

//   FuncGraphBuilderPtr CreateFuncGraphBuilder() { return std::make_shared<FuncGraphBuilder>(true); }

//   AbstractBasePtr CreateAbstractTensor(TypeId type_id, const ShapeVector &shape) {
//     return std::make_shared<abstract::AbstractTensor>(TypeIdToType(type_id), shape);
//   }

//   AbstractBasePtr CreateAbstractRefTensor(const abstract::AbstractTensorPtr &ref_value, const ValuePtr &ref_key_value) {
//     return std::make_shared<abstract::AbstractRefTensor>(ref_value, ref_key_value);
//   }

//   AbstractBasePtr CreateAbstractScalar(const std::string &str) {
//     return std::make_shared<abstract::AbstractScalar>(str);
//   }

//   AbstractBasePtr CreateAbstractScalar(int64_t value) { return std::make_shared<abstract::AbstractScalar>(value); }

//   AbstractBasePtr CreateAbstractTuple(const AbstractBasePtrList &elements) {
//     return std::make_shared<abstract::AbstractTuple>(elements);
//   }

//   AbstractBasePtr CreateAbstractList(const AbstractBasePtrList &elements) {
//     return std::make_shared<abstract::AbstractList>(elements);
//   }

//   AbstractBasePtr CreateAbstractDict(const std::vector<abstract::AbstractElementPair> &elements) {
//     return std::make_shared<abstract::AbstractDictionary>(elements);
//   }

//   py::object CreateIntTensorObject(const ShapeVector &shape_vec) {
//     py::tuple shape(shape_vec.size());
//     for (size_t i = 0; i < shape_vec.size(); ++i) {
//       shape[i] = py::int_(shape_vec[i]);
//     }
//     constexpr auto func_graph_builder_mod = "gtest_input.pipeline.pi.func_graph_builder";
//     py::module mod = python_adapter::GetPyModule(func_graph_builder_mod);
//     return python_adapter::CallPyModFn(mod, "create_int_tensor", shape);
//   }

//  public:
//   UT::PyFuncGraphFetcher get_py_fun_;
//   FuncGraphPairMapEquiv equiv_graph_;
//   NodeMapEquiv equiv_node_;
// };

// class TestAddLocalVariable : public TestFuncGraphBuilder {
//  public:
//   py::object GetParameterObj() {
//     constexpr auto common_module = "mindspore.common.tensor";
//     py::module mod = python_adapter::GetPyModule(common_module);
//     auto py_tensor = python_adapter::CallPyModFn(mod, "Tensor", 1.1);
//     // auto py_parameter = python_adapter::CallPyModFn(mod, "Parameter", py_tensor);
//     return py_tensor;
//   }
// };


// // Feature: Add local variable into func_graph_builder.
// // Description: Test the input which is Parameter.
// // Expectation: The expected abstract_wrapper is constructed.
// TEST_F(TestAddLocalVariable, IsParameterObject) {
//   FuncGraphBuilder func_graph_builder;
//   FuncGraphPtr graph = std::make_shared<FuncGraph>();
//   parse::Parser::UpdateTopFuncGraph(graph);
//   auto py_parameter = GetParameterObj();

//   auto wrapper = func_graph_builder.AddLocalVariable(py_parameter);
//   ASSERT_NE(wrapper, nullptr);
//   const auto &abstract_tensor = CreateAbstractTensor(kNumberTypeFloat32, ShapeVector{});
//   const auto &expect_abstract_ref_tensor =
//     CreateAbstractRefTensor(std::dynamic_pointer_cast<abstract::AbstractTensor>(abstract_tensor), kValueAny);
//   ASSERT_EQ(*(wrapper->abstract()), *expect_abstract_ref_tensor);
// }

// }  // namespace pynative
// }  // namespace mindspore