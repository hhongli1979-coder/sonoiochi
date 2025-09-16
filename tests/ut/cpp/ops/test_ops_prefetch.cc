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
#include <vector>
#include <memory>
#include "common/common_test.h"
#include "ir/dtype/type.h"
#include "ir/primitive.h"
#include "utils/tensor_construct_utils.h"
#include "abstract/dshape.h"
#include "abstract/abstract_value.h"
#include "ops/test_ops.h"
#include "ops/test_ops_cmp_utils.h"
#include "infer/ops_func_impl/prefetch.h"
#include "ops/test_value_utils.h"


namespace mindspore{
namespace ops{

// input and output params
struct PrefetchParams {
    // input
    ShapeVector x_shape;
    TypePtr x_type;
    ValuePtr depend_nodes;
    ValuePtr sync;
    // output
    ShapeVector output_shape;
    TypePtr output_type;
};

class TestPrefetch : public TestOps, public testing::WithParamInterface<PrefetchParams> {};

TEST_P(TestPrefetch, dyn_shape) {
    // get params
    const auto &param = GetParam();

    // build abstract struct of inputs
    auto x = std::make_shared<abstract::AbstractTensor>(param.x_type, param.x_shape); // tensor inputs
    auto depend_nodes = param.depend_nodes->ToAbstract(); // scalar inputs
    auto sync = param.sync->ToAbstract();

    // build expected struct of outputs (BaseShape, Type)
    auto expect_shape = 
        std::make_shared<abstract::Shape>(param.output_shape);
    auto expect_type =
        std::make_shared<TensorType>(param.output_type);

    // generate operator sample
    PrefetchFuncImpl prefetch_func_impl;
    auto prim = std::make_shared<Primitive>("Prefetch");

    // get real shape & output and compare real VS expected
    auto real_type = prefetch_func_impl.InferType(prim, {x, depend_nodes, sync}); // InferType -> real type
    ASSERT_TRUE(*real_type == *expect_type);

    MS_LOG(ERROR) << "type check finished !";
    MS_LOG(ERROR) << "real type: " << real_type;
    MS_LOG(ERROR) << "expt type: " << expect_type;
    if (*real_type == *expect_type){
        MS_LOG(ERROR) << "real_type == expect_type";
    }
    
    auto real_shape = prefetch_func_impl.InferShape(prim, {x, depend_nodes, sync});
    ASSERT_TRUE(*real_shape == *expect_shape);

    MS_LOG(ERROR) << "shape check finished !";
    MS_LOG(ERROR) << "real shape: " << real_shape;
    MS_LOG(ERROR) << "expt shape: " << expect_shape;
    if (*real_shape == *expect_shape){
        MS_LOG(ERROR) << "real_shape == expect_shape";
    }
    

}

//  测试用例批量测试参数
INSTANTIATE_TEST_CASE_P(
  TestPrefetch, TestPrefetch,
  testing::Values(
    PrefetchParams{{1}              , kFloat32, CreateScalar<int64_t>(0), CreateScalar<bool>(true), {1},                kFloat32},
    PrefetchParams{{6}              , kFloat32, CreateScalar<int64_t>(0), CreateScalar<bool>(true), {6},                kFloat32},
    PrefetchParams{{6, 7}           , kFloat32, CreateScalar<int64_t>(0), CreateScalar<bool>(true), {6, 7},             kFloat32},
    PrefetchParams{{6, 7, 8}        , kFloat32, CreateScalar<int64_t>(0), CreateScalar<bool>(true), {6, 7, 8},          kFloat32},
    PrefetchParams{{6, 7, 8, 9}     , kFloat32, CreateScalar<int64_t>(0), CreateScalar<bool>(true), {6, 7, 8, 9},       kFloat32},
    PrefetchParams{{6, 7, 8, 9, 10} , kFloat32, CreateScalar<int64_t>(0), CreateScalar<bool>(true), {6, 7, 8, 9, 10},   kFloat32},

    PrefetchParams{{1}              , kFloat32, CreateScalar<int64_t>(0), CreateScalar<bool>(false), {1},                kFloat32},
    PrefetchParams{{6}              , kFloat32, CreateScalar<int64_t>(0), CreateScalar<bool>(false), {6},                kFloat32},
    PrefetchParams{{6, 7}           , kFloat32, CreateScalar<int64_t>(0), CreateScalar<bool>(false), {6, 7},             kFloat32},
    PrefetchParams{{6, 7, 8}        , kFloat32, CreateScalar<int64_t>(0), CreateScalar<bool>(false), {6, 7, 8},          kFloat32},
    PrefetchParams{{6, 7, 8, 9}     , kFloat32, CreateScalar<int64_t>(0), CreateScalar<bool>(false), {6, 7, 8, 9},       kFloat32},
    PrefetchParams{{6, 7, 8, 9, 10} , kFloat32, CreateScalar<int64_t>(0), CreateScalar<bool>(false), {6, 7, 8, 9, 10},   kFloat32},

    PrefetchParams{{6, 7, 8, 9}, kFloat32, CreateTuple({0}), CreateScalar<bool>(true), {6, 7, 8, 9}, kFloat32},
    PrefetchParams{{6, 7, 8, 9}, kFloat32, CreateTuple({1}), CreateScalar<bool>(false), {6, 7, 8, 9}, kFloat32},
    PrefetchParams{{6, 7, 8, 9}, kFloat32, CreateTuple({1,2,3}), CreateScalar<bool>(true), {6, 7, 8, 9}, kFloat32},
    PrefetchParams{{6, 7, 8, 9}, kFloat32, CreateTuple({1,2,3,4}), CreateScalar<bool>(false), {6, 7, 8, 9}, kFloat32},
    PrefetchParams{{6, 7, 8, 9}, kFloat32, CreateTuple({1,2,3,4,5}), CreateScalar<bool>(true), {6, 7, 8, 9}, kFloat32},

    PrefetchParams{{6, 7, 8, 9}, kInt16, CreateScalar<int64_t>(0), CreateScalar<bool>(true), {6, 7, 8, 9}, kInt16},
    PrefetchParams{{6, 7, 8, 9}, kInt32, CreateScalar<int64_t>(0), CreateScalar<bool>(true), {6, 7, 8, 9}, kInt32},
    PrefetchParams{{6, 7, 8, 9}, kInt64, CreateScalar<int64_t>(0), CreateScalar<bool>(true), {6, 7, 8, 9}, kInt64}
  
  ));

}
}
