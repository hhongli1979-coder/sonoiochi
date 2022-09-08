/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "ops/max_pool3d.h"
#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include <cmath>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"
#include "utils/ms_context.h"
#include "ops/base_operator.h"
#include "ops/pooling_operator.h"

namespace mindspore {
namespace ops {
//MIND_API_BASE_IMPL(MaxPool3D, PrimitiveC, Pooling);

void MaxPool3D::Init(const std::vector<int64_t> &kernel_size, const std::vector<int64_t> &stride,
                     const PadMode &pad_mode, const Format &format, const std::vector<int64_t> &pad,
                     const RoundMode &round_mode) {
  this->set_pad_mode(pad_mode);
  this->set_kernel_size(kernel_size);
  this->set_strides(stride);
  this->set_format(format);
  this->set_pad(pad);
  this->set_round_mode(round_mode);
}

//OPERATOR_CREATOR_REG(kNameMaxPool3D, MaxPool3D);
MIND_API_OPERATOR_IMPL(MaxPool3D, Pooling);
REGISTER_PRIMITIVE_C(kNameMaxPool3D, MaxPool3D);
}  // namespace ops
}  // namespace mindspore
