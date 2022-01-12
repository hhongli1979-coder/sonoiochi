/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CORE_OPS_SPARSE_SLICE_GRAD_H_
#define MINDSPORE_CORE_OPS_SPARSE_SLICE_GRAD_H_

#include <memory>
#include <vector>
#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {

constexpr auto kNameSparseSliceGrad = "SparseSliceGrad";

class SparseSliceGrad : public PrimitiveC {
 public:
  /// \brief Constructor.
  SparseSliceGrad() : PrimitiveC(kNameSparseSliceGrad) { InitIOName({"backprop_val_grad", "indices", "start", "new_indices"}, {"y_grad"}); }
  /// \brief Destructor.
  ~SparseSliceGrad() = default;
  MS_DECLARE_PARENT(SparseSliceGrad, PrimitiveC);
  /// \brief Init.
  /// void Init() {}
};
AbstractBasePtr SparseSliceGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                   const std::vector<AbstractBasePtr> &input_args);
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_SPARSE_SLICE_GRAD_H_

