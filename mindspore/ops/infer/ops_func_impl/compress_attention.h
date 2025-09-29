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
#ifndef MINDSPORE_CCSRC_OPS_OPS_FUNC_IMPL_COMPRESS_ATTENTION_H_
#define MINDSPORE_CCSRC_OPS_OPS_FUNC_IMPL_COMPRESS_ATTENTION_H_

#include <vector>
#include <memory>
#include "ops/base_operator.h"
#include "ops/primitive_c.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "ir/tensor.h"
#include "ir/type.h"

namespace mindspore {
namespace ops {

class CompressAttention : public BaseOperator {
 public:
  CompressAttention() : BaseOperator("compress_attention") {}
  ~CompressAttention() = default;
  MS_DECLARE_PARENT(CompressAttention, BaseOperator);
};

class CompressAttentionInferShape : public CompressAttention {
 public:
  CompressAttentionInferShape() : CompressAttention() {}
  ~CompressAttentionInferShape() = default;
  MS_DECLARE_PARENT(CompressAttentionInferShape, CompressAttention);
};

class CompressAttentionInferType : public CompressAttention {
 public:
  CompressAttentionInferType() : CompressAttention() {}
  ~CompressAttentionInferType() = default;
  MS_DECLARE_PARENT(CompressAttentionInferType, CompressAttention);
};

std::vector<ShapeVector> CompressAttentionInferShape(const PrimitivePtr &primitive,
                                                     const std::vector<AbstractBasePtr> &input_args);
TypePtr CompressAttentionInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args);

}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_OPS_OPS_FUNC_IMPL_COMPRESS_ATTENTION_H_
