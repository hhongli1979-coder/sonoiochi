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

#include <memory>
#include <vector>
#include "common/common_test.h"
#include "ops/compress_attention.h"
#include "ops/infer/ops_func_impl/compress_attention.h"
#include "ir/tensor.h"
#include "ir/type.h"
#include "ir/abstract.h"

namespace mindspore {
namespace ops {

class TestCompressAttention : public UT::Common {
 public:
  TestCompressAttention() {}
  void SetUp() {}
  void TearDown() {}
};

TEST_F(TestCompressAttention, test_compress_attention_basic) {
  // 测试基本功能
  auto op = std::make_shared<CompressAttention>();
  EXPECT_NE(op, nullptr);
}

TEST_F(TestCompressAttention, test_compress_attention_infer_shape) {
  // 测试形状推断
  auto op = std::make_shared<CompressAttention>();
  
  // 创建输入张量
  std::vector<int64_t> shape = {2, 8, 512, 768};
  auto query = std::make_shared<abstract::AbstractTensor>(std::make_shared<Type>(kNumberTypeFloat32), shape);
  auto key = std::make_shared<abstract::AbstractTensor>(std::make_shared<Type>(kNumberTypeFloat32), shape);
  auto value = std::make_shared<abstract::AbstractTensor>(std::make_shared<Type>(kNumberTypeFloat32), shape);
  
  // 测试形状推断
  auto primitive = std::make_shared<CompressAttention>();
  std::vector<AbstractBasePtr> input_args = {query, key, value};
  
  auto shapes = CompressAttentionInferShape(primitive, input_args);
  auto types = CompressAttentionInferType(primitive, input_args);
  
  // 验证输出形状
  EXPECT_EQ(shapes.size(), 3);
}

}  // namespace ops
}  // namespace mindspore
