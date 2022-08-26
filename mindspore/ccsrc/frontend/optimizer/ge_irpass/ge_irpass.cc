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

#include "frontend/optimizer/ge_irpass/ge_irpass.h"
#include "frontend/optimizer/ge_irpass/ge/ge_tensor_array.h"
#include "frontend/optimizer/ge_irpass/ge/sparse_softmax_cross_entropy_with_logits_split.h"
#include "frontend/optimizer/ge_irpass/ge/avg_pool_grad_for_ge.h"
#include "frontend/optimizer/ge_irpass/ge/dropout_for_ge.h"
#include "frontend/optimizer/ge_irpass/ge/lamb_split.h"
#include "frontend/optimizer/ge_irpass/ge/clip_by_norm_split.h"
namespace mindspore {
namespace opt {
namespace irpass {
OptimizeGEIRPassLib::OptimizeGEIRPassLib() {
  // ge_tensor_array_link_flow
  ge_tensor_array_add_flow_ = MakeSubstitution(std::make_shared<GeTensorArrayAddFlow>(), "ge_tensor_array_add_flow",
                                               {prim::kPrimTensorArrayWrite, prim::kPrimTensorArrayGather});
  // ge_tensor_array_cast_index
  ge_tensor_array_cast_index_ = MakeSubstitution(std::make_shared<GeTensorArrayCastIndex>(),
                                                 "ge_tensor_array_cast_index", prim::kPrimTensorArrayWrite);
  // sparse_softmax_cross_entropy_with_logits split for ge
  sparse_softmax_cross_entropy_with_logits_ = MakeSubstitution(
    std::make_shared<SparseSoftmaxCrossEntropyWithLogitsSplit>(), "sparse_softmax_cross_entropy_with_logits_", IsCNode);
  // process AvgPoolGrad for ge
  avg_pool_grad_for_ge_ =
    MakeSubstitution(std::make_shared<AvgPoolGradForGE>(), "avg_pool_grad_for_ge", prim::kPrimAvgPoolGrad);

  // process Dropout and DropoutGrad for ge
  dropout_for_ge_ = MakeSubstitution(std::make_shared<DropoutForGE>(), "dropout_for_ge", prim::kPrimDropout);
  dropout_grad_for_ge_ =
    MakeSubstitution(std::make_shared<DropoutGradForGE>(), "dropout_grad_for_ge", prim::kPrimDropoutGrad);
  lamb_for_ge_ = MakeSubstitution(std::make_shared<LambForGE>(), "lamb_for_ge", prim::kPrimLamb);
  clip_by_norm_for_ge_ =
    MakeSubstitution(std::make_shared<ClipByNormForGE>(), "clip_by_norm_for_ge", prim::kPrimClipByNorm);
}
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
