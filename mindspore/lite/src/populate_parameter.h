/**
 * Copyright 2019-2020 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_KERNEL_CPU_ARM_POPULATE_PARAMETER_H
#define MINDSPORE_CCSRC_KERNEL_CPU_ARM_POPULATE_PARAMETER_H

#include "schema/anf_ir_generated.h"
#include "ir/anf.h"
#include "src/ops/ops.h"
#include "backend/arm/opclib/op_base.h"

namespace mindspore::kernel {
OpParameter *PopulateParameter(const schema::CNode &cNode);

OpParameter *PopulateParameter(const CNodePtr &cNode);

lite::Primitive *PopulatePrimitive(const CNodePtr &cnodePtr);
}  // namespace mindspore::kernel
#endif  // MINDSPORE_CCSRC_KERNEL_CPU_ARM_POPULATE_PARAMETER_H
