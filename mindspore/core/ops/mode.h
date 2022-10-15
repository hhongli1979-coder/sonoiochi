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

#ifndef MINDSPORE_CORE_OPS_BARTLETT_WINDOW_H_
#define MINDSPORE_CORE_OPS_BARTLETT_WINDOW_H_
#include <vector>
#include <memory>
#include "ops/base_operator.h"
#include "mindapi/base/types.h"

namespace mindspore {
namespace ops {
constexpr auto kNameMode = "Mode";
class MIND_API Mode : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(Mode);
  Mode() : BaseOperator(kNameMode) { InitIOName({"x"}, {"values", "indices"}); }
   /// \brief Init.
  void Init(const int dim,const bool keepdim);
  /// brief Set dim.
  void set_dim(const int dim);
  int get_dim() const;
  /// \brief Set keepdim.
  void set_keepdim(const bool keepdim);
  bool get_keepdim() const;
};

abstract::AbstractBasePtr ModeInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                              const std::vector<abstract::AbstractBasePtr> &input_args);

}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_BARTLETTWINDOW_H_