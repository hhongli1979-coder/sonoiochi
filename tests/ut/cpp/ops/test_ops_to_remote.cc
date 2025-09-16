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
#include "infer/ops_func_impl/to_remote.h"
#include "ops/test_value_utils.h"


namespace mindspore{
namespace ops{

// 输入输出参数
struct ToRemoteParams {
    // INPUT
    ShapeVector x_shape;
    TypePtr x_type;
    ValuePtr depend_nodes;
    ValuePtr sync;
    // OUTPUT
    ShapeVector output_shape;
    TypePtr output_type;
};

class TestToRemote : public TestOps, public testing::WithParamInterface<ToRemoteParams> {};

// 测试代码主体
TEST_P(TestToRemote, dyn_shape) {
    // 获取测试参数
    const auto &param = GetParam();
    // 构造Tensor输入的Abstract结构
    auto x = std::make_shared<abstract::AbstractTensor>(param.x_type, param.x_shape);
    // 构造其他输入的Abstact结构
    auto depend_nodes = param.depend_nodes->ToAbstract();
    auto sync = param.sync->ToAbstract();

    // 构造期望的输出BaseShape和Type结构
    auto output_shape = std::make_shared<abstract::Shape>(param.output_shape);
    // auto indices_shape = std::make_shared<abstract::Shape>(param.indices_shape);
    auto expect_shape = 
        output_shape;
        // std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{output_shape});
    auto expect_type =
        std::make_shared<TensorType>(param.output_type);
        // std::make_shared<Tuple>(std::vector<TypePtr>{std::make_shared<TensorType>(param.output_type)});

    // 生成算子infer示例
    ToRemoteFuncImpl to_remote_func_impl;
    auto prim = std::make_shared<Primitive>("ToRemote");

    // 调用算子InferShapa InderType，并与期望进行对比

    auto real_dtype = to_remote_func_impl.InferType(prim, {x, depend_nodes, sync});
    ASSERT_TRUE(*real_dtype == *expect_type);

    MS_LOG(ERROR) << real_dtype;
    MS_LOG(ERROR) << expect_type;
    
    auto real_shape = to_remote_func_impl.InferShape(prim, {x, depend_nodes, sync});
    ASSERT_TRUE(*real_shape == *expect_shape);

    MS_LOG(ERROR) << "shape check finished !";
    if (*real_shape == *expect_shape){
        MS_LOG(ERROR) << "real_shape == expect_shape";
    }
    

}

//  测试用例批量测试参数
INSTANTIATE_TEST_CASE_P(
  TestToRemote, TestToRemote,
  testing::Values(
    ToRemoteParams{{1}              , kFloat32, CreateScalar<int64_t>(0), CreateScalar<bool>(true), {1},                kFloat32},
    ToRemoteParams{{6}              , kFloat32, CreateScalar<int64_t>(0), CreateScalar<bool>(true), {6},                kFloat32},
    ToRemoteParams{{6, 7}           , kFloat32, CreateScalar<int64_t>(0), CreateScalar<bool>(true), {6, 7},             kFloat32},
    ToRemoteParams{{6, 7, 8}        , kFloat32, CreateScalar<int64_t>(0), CreateScalar<bool>(true), {6, 7, 8},          kFloat32},
    ToRemoteParams{{6, 7, 8, 9}     , kFloat32, CreateScalar<int64_t>(0), CreateScalar<bool>(true), {6, 7, 8, 9},       kFloat32},
    ToRemoteParams{{6, 7, 8, 9, 10} , kFloat32, CreateScalar<int64_t>(0), CreateScalar<bool>(true), {6, 7, 8, 9, 10},   kFloat32},

    ToRemoteParams{{1}              , kFloat32, CreateScalar<int64_t>(0), CreateScalar<bool>(false), {1},                kFloat32},
    ToRemoteParams{{6}              , kFloat32, CreateScalar<int64_t>(0), CreateScalar<bool>(false), {6},                kFloat32},
    ToRemoteParams{{6, 7}           , kFloat32, CreateScalar<int64_t>(0), CreateScalar<bool>(false), {6, 7},             kFloat32},
    ToRemoteParams{{6, 7, 8}        , kFloat32, CreateScalar<int64_t>(0), CreateScalar<bool>(false), {6, 7, 8},          kFloat32},
    ToRemoteParams{{6, 7, 8, 9}     , kFloat32, CreateScalar<int64_t>(0), CreateScalar<bool>(false), {6, 7, 8, 9},       kFloat32},
    ToRemoteParams{{6, 7, 8, 9, 10} , kFloat32, CreateScalar<int64_t>(0), CreateScalar<bool>(false), {6, 7, 8, 9, 10},   kFloat32},

    ToRemoteParams{{6, 7, 8, 9}, kFloat32, CreateTuple({0}), CreateScalar<bool>(true), {6, 7, 8, 9}, kFloat32},
    ToRemoteParams{{6, 7, 8, 9}, kFloat32, CreateTuple({1}), CreateScalar<bool>(false), {6, 7, 8, 9}, kFloat32},
    ToRemoteParams{{6, 7, 8, 9}, kFloat32, CreateTuple({1,2,3}), CreateScalar<bool>(true), {6, 7, 8, 9}, kFloat32},
    ToRemoteParams{{6, 7, 8, 9}, kFloat32, CreateTuple({1,2,3,4}), CreateScalar<bool>(false), {6, 7, 8, 9}, kFloat32},
    ToRemoteParams{{6, 7, 8, 9}, kFloat32, CreateTuple({1,2,3,4,5}), CreateScalar<bool>(true), {6, 7, 8, 9}, kFloat32},

    ToRemoteParams{{6, 7, 8, 9}, kInt16, CreateScalar<int64_t>(0), CreateScalar<bool>(true), {6, 7, 8, 9}, kInt16},
    ToRemoteParams{{6, 7, 8, 9}, kInt32, CreateScalar<int64_t>(0), CreateScalar<bool>(true), {6, 7, 8, 9}, kInt32},
    ToRemoteParams{{6, 7, 8, 9}, kInt64, CreateScalar<int64_t>(0), CreateScalar<bool>(true), {6, 7, 8, 9}, kInt64}
    // require: dtype(input) = dtype(output), eg, the test below would fail
    // ToRemoteParams{{6, 7, 8}, kInt64, CreateScalar<int64_t>(0), CreateScalar<bool>(true), {6, 7, 8}, kFloat32},
    
    ));

}
}
