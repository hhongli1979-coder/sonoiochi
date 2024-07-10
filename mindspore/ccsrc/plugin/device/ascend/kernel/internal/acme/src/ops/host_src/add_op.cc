/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "acme/src/ops/host_src/add_op.h"

namespace mindspore {
namespace acme {
AddOp::AddOp(const InputsImmutableInfoList &inputs_ii, const OutputsImmutableInfoList &outputs_ii) : AsdElewiseOp(inputs_ii, outputs_ii, AsdOps::OpParam::Elewise::ELEWISE_ADD) {}
}  // namespace acme
}  // namespace mindspore
