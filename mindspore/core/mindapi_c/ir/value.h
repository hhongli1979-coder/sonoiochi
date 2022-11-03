/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CORE_MINDAPI_C_IR_VALUE_H_
#define MINDSPORE_CORE_MINDAPI_C_IR_VALUE_H_

#include "mindapi_c/base/macros.h"
#include "mindapi_c/base/status.h"
#include "mindapi_c/ir/context.h"
#include "stddef.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef void *ValueHandle;

MIND_C_API ValueHandle MSMakeValueTuple(ResMgrHandle res_mgr, const ValueHandle elements[], size_t nums_input);

MIND_C_API ValueHandle MSMakeValueBool(ResMgrHandle res_mgr, bool v);

MIND_C_API bool MSGetValueBool(ValueHandle value, STATUS *error);

MIND_C_API ValueHandle MSMakeValueString(ResMgrHandle res_mgr, char *v);

MIND_C_API ValueHandle MSMakeValueFloat32(ResMgrHandle res_mgr, float v);

MIND_C_API float MSGetValueFloat(ValueHandle value, STATUS *error);

MIND_C_API ValueHandle MSMakeValueUInt8(ResMgrHandle res_mgr, __UINT8_TYPE__ v);

MIND_C_API __UINT8_TYPE__ MSGetValueUInt8(ValueHandle value, STATUS *error);

MIND_C_API ValueHandle MSMakeValueInt8(ResMgrHandle res_mgr, __INT8_TYPE__ v);

MIND_C_API __INT8_TYPE__ MSGetValueInt8(ValueHandle value, STATUS *error);

MIND_C_API ValueHandle MSMakeValueInt16(ResMgrHandle res_mgr, __INT16_TYPE__ v);

MIND_C_API __INT16_TYPE__ MSGetValueInt16(ValueHandle value, STATUS *error);

MIND_C_API ValueHandle MSMakeValueInt32(ResMgrHandle res_mgr, __INT32_TYPE__ v);

MIND_C_API __INT32_TYPE__ MSGetValueInt32(ValueHandle value, STATUS *error);

MIND_C_API ValueHandle MSMakeValueInt64(ResMgrHandle res_mgr, __INT64_TYPE__ v);

MIND_C_API __INT64_TYPE__ MSGetValueInt64(ValueHandle value, STATUS *error);

#ifdef __cplusplus
}
#endif
#endif  // MINDSPORE_CORE_MINDAPI_C_IR_VALUE_H_
