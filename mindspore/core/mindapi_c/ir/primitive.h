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

#ifndef MINDSPORE_CORE_MINDAPI_C_IR_PRIMITIVE_H_
#define MINDSPORE_CORE_MINDAPI_C_IR_PRIMITIVE_H_

#include "mindapi_c/base/macros.h"
#include "mindapi_c/ir/context.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef void *PrimitiveHandle;

/// \brief Create primitive with the given name.
///
/// \param[in] name The primitive name.
MIND_C_API PrimitiveHandle MSPrimitive(ResMgrHandle res_mgr, const char *name);

#ifdef __cplusplus
}
#endif
#endif  // MINDSPORE_CORE_MINDAPI_C_IR_PRIMITIVE_H_
