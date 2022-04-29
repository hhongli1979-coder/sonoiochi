/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_SPARSE_SOFTMAX_CROSSENTROPY_WITH_LOGITS_TRANSFORM_H
#define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_SPARSE_SOFTMAX_CROSSENTROPY_WITH_LOGITS_TRANSFORM_H

#include "ir/func_graph.h"
#include "frontend/operator/ops.h"
#include "frontend/optimizer/irpass.h"

namespace mindspore {
namespace opt {
// Transform batchnorm in ge pipeline
void SparseSoftmaxCrossEntropyWithLogitsTransform(const FuncGraphPtr &root, const FuncGraphManagerPtr &manager);
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_SPARSE_SOFTMAX_CROSSENTROPY_WITH_LOGITS_TRANSFORM_H
