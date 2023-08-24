/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "ops/ops_func_impl/uniform_real.h"

#include <memory>
#include <vector>

#include "abstract/dshape.h"
#include "base/base.h"
#include "ops/op_name.h"
#include "ops/op_utils.h"
#include "ir/primitive.h"
#include "utils/convert_utils_base.h"
#include "utils/shape_utils.h"
#include "utils/log_adapter.h"

namespace mindspore::ops {
int32_t UniformRealFuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                             const std::vector<AbstractBasePtr> &input_args) const {
  const int64_t kMinInputNum = 1;
  const int64_t kMaxInputNum = 3;
  auto input_num = SizeToLong(input_args.size());
  MS_CHECK_VALUE(kMinInputNum <= input_num && input_num <= kMaxInputNum,
                 CheckAndConvertUtils::FormatCheckInRangeMsg("input numbers", input_num, kIncludeBoth,
                                                             {kMinInputNum, kMaxInputNum}, primitive));
  return OP_CHECK_SUCCESS;
}
}  // namespace mindspore::ops
