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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_GE_IRPASS_H_
#define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_GE_IRPASS_H_

#include <memory>

#include "frontend/optimizer/irpass.h"
#include "frontend/optimizer/optimizer.h"
#include "frontend/optimizer/opt.h"
#include "frontend/optimizer/anf_visitor.h"

namespace mindspore {
namespace opt {
namespace irpass {
// the collection of irpass for optimie action
class OptimizeGEIRPassLib {
 public:
  OptimizeGEIRPassLib();
  ~OptimizeGEIRPassLib() = default;

  // ge TensorArray process
  SubstitutionPtr ge_tensor_array_add_flow_;
  SubstitutionPtr ge_tensor_array_cast_index_;

  // sparse_softmax_cross_entropy_with_logits split for GE
  SubstitutionPtr sparse_softmax_cross_entropy_with_logits_;
  // ge AvgPoolGrad process
  SubstitutionPtr avg_pool_grad_for_ge_;

  // ge Dropout DropoutGrad process
  SubstitutionPtr dropout_for_ge_;
  SubstitutionPtr dropout_grad_for_ge_;
  // ge Lamb process
  SubstitutionPtr lamb_for_ge_;
  // ge ClipByNorm process
  SubstitutionPtr clip_by_norm_for_ge_;
};
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_GE_IRPASS_H_
