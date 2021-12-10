/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CORE_OPS_CHECK_NUMERICS_H_
#define MINDSPORE_CORE_OPS_CHECK_NUMERICS_H_
#include <map>
#include <vector>
#include <string>
#include <memory>
#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
constexpr auto kNameCheckNumerics = "CheckNumerics";
/// \brief Check that the input contains NaN or Inf.
///  Refer to Python API@ref mindspore.ops.CheckNumerics for more details.
class MS_CORE_API CheckNumerics : public PrimitiveC {
 public:
  /// \brief Constructor.
  CheckNumerics() : PrimitiveC(kNameCheckNumerics) {}
  explicit CheckNumerics(const std::string k_name) : PrimitiveC(k_name) {}
  /// \brief Destructor.
  ~CheckNumerics() = default;
  MS_DECLARE_PARENT(CheckNumerics, PrimitiveC);
  /// \brief Init. Refer to the parameters of Python API @ref mindspore.ops.CheckNumerics for the inputs.
  void Init(const std::string message);
  /// \brief Set message.
  void set_message(const std::string message 	);
  /// \brief Get message.
  ///
  /// \return message.
  std::string get_message() const;
};
AbstractBasePtr CheckNumericsInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                               const std::vector<AbstractBasePtr> &input_args);
}  // namespace ops
}  // namespace mindspore


#endif  // MINDSPORE_CORE_OPS_CHECK_NUMERICS_H_