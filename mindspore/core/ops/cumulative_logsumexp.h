<<<<<<< HEAD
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
<<<<<<< HEAD

#ifndef MINDSPORE_CORE_OPS_CUMULATIVELOGSUMEXP_H_
#define MINDSPORE_CORE_OPS_CUMULATIVELOGSUMEXP_H_
=======
#ifndef MINDSPORE_CORE_OPS_CUMULATIVE_LOGSUMEXP_H_
#define MINDSPORE_CORE_OPS_CUMULATIVE_LOGSUMEXP_H_

>>>>>>> c5118fd8b6 ([feat] [assistant] [I5EWKM] add new math operator CumulativeLogsumexp)
#include <vector>
#include <memory>

#include "ops/base_operator.h"
#include "mindapi/base/types.h"

namespace mindspore {
namespace ops {
constexpr auto kNameCumulativeLogsumexp = "CumulativeLogsumexp";
/// \brief Computes the cumulative log-sum-exp of input tensor along axis.
/// Refer to Python API @ref mindspore.ops.CumulativeLogsumexp for more details.
class MIND_API CumulativeLogsumexp : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(CumulativeLogsumexp);
  /// \brief Constructor.
  CumulativeLogsumexp() : BaseOperator(kNameCumulativeLogsumexp) {}
  /// \brief Init. Refer to the parameters of Python API @ref mindspore.ops.CumulativeLogsumexp for the inputs.
  void Init(const bool exclusive, const bool reverse);
  /// \brief Set exclusive.
  void set_exclusive(const bool exclusive);
  /// \brief Set reverse.
  void set_reverse(const bool reverse);
  /// \brief Set axis.
  void set_axis(const int64_t axis);
  /// \brief Get exclusive.
  ///
  /// \return exclusive.
  bool get_exclusive() const;
  /// \brief Get reverse.
  ///
  /// \return reverse.
  bool get_reverse() const;
  ///
  /// \return axis.
  int64_t get_axis() const;
};
abstract::AbstractBasePtr CumulativeLogsumexpInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
<<<<<<< HEAD
                                                   const std::vector<abstract::AbstractBasePtr> &input_args);
=======
                                      const std::vector<abstract::AbstractBasePtr> &input_args);
>>>>>>> c5118fd8b6 ([feat] [assistant] [I5EWKM] add new math operator CumulativeLogsumexp)
using PrimCumulativeLogsumexp = std::shared_ptr<CumulativeLogsumexp>;
}  // namespace ops
}  // namespace mindspore

<<<<<<< HEAD
#endif  // MINDSPORE_CORE_OPS_CUMULATIVELOGSUMEXP_H_
=======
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
#ifndef MINDSPORE_CORE_OPS_CUMULATIVE_LOGSUMEXP_H_
#define MINDSPORE_CORE_OPS_CUMULATIVE_LOGSUMEXP_H_
#include <map>
#include <vector>
#include <string>
#include <memory>

#include "ops/base_operator.h"
#include "mindapi/base/types.h"

namespace mindspore {
namespace ops {
constexpr auto kNameCumulativeLogsumexp = "CumulativeLogsumexp";
class MIND_API CumulativeLogsumexp : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(CumulativeLogsumexp);
  CumulativeLogsumexp() : BaseOperator(kNameCumulativeLogsumexp) { InitIOName({"x", "axis"}, {"y"}); }
  void Init() const {}
};

abstract::AbstractBasePtr CumulativeLogsumexpInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                                   const std::vector<abstract::AbstractBasePtr> &input_args);
}  // namespace ops
}  // namespace mindspore
#endif  // MINDSPORE_CORE_OPS_CUMULATIVE_LOGSUMEXP_H_
>>>>>>> 999ff30864 ([assistant][ops]Add math operator CumulativeLogsumexp)
=======
#endif  // MINDSPORE_CORE_OPS_CUMULATIVE_LOGSUMEXP_H_
>>>>>>> c5118fd8b6 ([feat] [assistant] [I5EWKM] add new math operator CumulativeLogsumexp)
