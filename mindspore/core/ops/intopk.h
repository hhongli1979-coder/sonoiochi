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

#ifndef MINDSPORE_CORE_OPS_INTOPK_H_
#define MINDSPORE_CORE_OPS_INTOPK_H_
#include <vector>
#include <memory>
#include <string>
#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
constexpr auto kNameInTopK = "InTopK";
/// \brief Finds values and indices of the k largest entries along the last dimension.
/// Refer to Python API @ref mindspore.ops.InTopK for more details.
class MS_CORE_API InTopK : public PrimitiveC {
 public:
  /// \brief Constructor.
  explicit InTopK(const std::string &k_name = kNameInTopK) : PrimitiveC(k_name) {
    InitIOName({"x1", "x2", "k"}, {"y"});
  }
  /// \brief Destructor.
  ~InTopK() = default;
  MS_DECLARE_PARENT(InTopK, PrimitiveC);
  /// \brief Init. Refer to the parameters of Python API @ref mindspore.ops.InTopK for the inputs.
  void Init(const int64_t k);
  /// \brief Set sorted.
  // void set_sorted(const bool sorted);
  /// \brief Get sorted.
  ///
  /// \return sorted.
  // bool get_sorted() const;
  void set_k(const int64_t k);
  int64_t get_k() const;
};
AbstractBasePtr InTopKInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                            const std::vector<AbstractBasePtr> &input_args);
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_INTOPK_H_
