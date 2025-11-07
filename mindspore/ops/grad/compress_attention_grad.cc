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

#include "ops/op_def/compress_attention.h"
#include "ops/grad/grad_implementations_ops.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
namespace {
constexpr auto kCompressAttentionGradOpName = "CompressAttentionGrad";
}

class CompressAttentionGrad : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(CompressAttentionGrad);
  CompressAttentionGrad() : BaseOperator(kCompressAttentionGradOpName) {}
};

MIND_API_IMPL(CompressAttentionGrad, BaseOperator);

REGISTER_PRIMITIVE_OP_IMPL(CompressAttentionGrad, prim::kPrimCompressAttentionGrad);
}  // namespace ops
}  // namespace mindspore
