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

#ifndef MINDSPORE_CORE_OPS_TRANSPOSE_H_
#define MINDSPORE_CORE_OPS_TRANSPOSE_H_
#include <vector>
#include <memory>
#include <string>
#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
constexpr auto kNameTridiagonalSolve = "TridiagonalSolve";
/// \brief Solves tridiagonal systems of equations .
/// Refer to Python API @ref mindspore.ops.TridiagonalSolve for more details.
class MS_CORE_API TridiagonalSolve : public PrimitiveC {
 public:
  /// \brief Constructor.
  explicit TridiagonalSolve(const std::string &k_name = kNameTridiagonalSolve) : PrimitiveC(k_name) {
    InitIOName({"diagonals", "rhs"}, {"y"});
  }
  /// \brief Destructor.
  ~TridiagonalSolve() = default;
  MS_DECLARE_PARENT(TridiagonalSolve, PrimitiveC);
  /// \brief Init. Refer to the parameters of Python API @ref mindspore.ops.TopK for the inputs.
  void Init(const bool sorted = false);
  /// \brief Set sorted.
  void set_sorted(const bool sorted);
  /// \brief Get sorted.
  ///
  /// \return sorted.
  bool get_sorted() const;
};
AbstractBasePtr TridiagonalSolveInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                      const std::vector<AbstractBasePtr> &input_args);
using PrimTridiagonalSolvePtr = std::shared_ptr<TridiagonalSolve>;
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_TOPK_H_
