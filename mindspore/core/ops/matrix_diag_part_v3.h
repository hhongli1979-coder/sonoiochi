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

#ifndef MINDSPORE_CORE_OPS_MATRIX_DIAG_PART_V3_H_
#define MINDSPORE_CORE_OPS_MATRIX_DIAG_PART_V3_H_

#include <map>
#include <vector>
#include <string>
#include <memory>
#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
constexpr auto kNameMatrixDiagPartV3 = "MatrixDiagPartV3";

class MS_CORE_API MatrixDiagPartV3 : public PrimitiveC {
 public:
  MatrixDiagPartV3() : PrimitiveC(kNameMatrixDiagPartV3) { InitIOName({"x", "k", "padding_value"}, {"y"}); }

  ~MatrixDiagPartV3() = default;

  MS_DECLARE_PARENT(MatrixDiagPartV3, PrimitiveC);
};

AbstractBasePtr MatrixDiagPartV3Infer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                      const std::vector<AbstractBasePtr> &input_args);

using PrimMatrixDiagPartV3Ptr = std::shared_ptr<MatrixDiagPartV3>;
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_MATRIX_DIAG_PART_V3_H_
