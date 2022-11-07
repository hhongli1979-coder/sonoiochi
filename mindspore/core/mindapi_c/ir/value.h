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

/// \brief Create ValueTuple value node
/// \param[in] res_mgr Resource manager that saves the value node
/// \param[in] elements Array of Value Node
/// \param[in] nums_input number of Value Nodes in the array
/// \return The pointer handle of the value node
MIND_C_API ValueHandle MSMakeValueTuple(ResMgrHandle res_mgr, const ValueHandle elements[], const size_t nums_input);

/// \brief Create bool value node
/// \param[in] res_mgr Resource manager that saves the value node
/// \param[in] v Given bool value
/// \return The pointer handle of the value node
MIND_C_API ValueHandle MSMakeValueBool(ResMgrHandle res_mgr, const bool v);

/// \brief Create string value node
/// \param[in] res_mgr Resource manager that saves the value node
/// \param[in] v Given char array
/// \return The pointer handle of the value node
MIND_C_API ValueHandle MSMakeValueString(ResMgrHandle res_mgr, const char *v);

/// \brief Create float32 value node
/// \param[in] res_mgr Resource manager that saves the value node
/// \param[in] v Given float32 value
/// \return The pointer handle of the value node
MIND_C_API ValueHandle MSMakeValueFloat32(ResMgrHandle res_mgr, const float v);

/// \brief Create UInt8 value node
/// \param[in] res_mgr Resource manager that saves the value node
/// \param[in] v Given UInt8 value
/// \return The pointer handle of the value node
MIND_C_API ValueHandle MSMakeValueUInt8(ResMgrHandle res_mgr, const __UINT8_TYPE__ v);

/// \brief Create int8 value node
/// \param[in] res_mgr Resource manager that saves the value node
/// \param[in] v Given int8 value
/// \return The pointer handle of the value node
MIND_C_API ValueHandle MSMakeValueInt8(ResMgrHandle res_mgr, const __INT8_TYPE__ v);

/// \brief Create int16 value node
/// \param[in] res_mgr Resource manager that saves the value node
/// \param[in] v Given int16 value
/// \return The pointer handle of the value node
MIND_C_API ValueHandle MSMakeValueInt16(ResMgrHandle res_mgr, const __INT16_TYPE__ v);

/// \brief Create int32 value node
/// \param[in] res_mgr Resource manager that saves the value node
/// \param[in] v Given int32 value
/// \return The pointer handle of the value node
MIND_C_API ValueHandle MSMakeValueInt32(ResMgrHandle res_mgr, const __INT32_TYPE__ v);

/// \brief Create int64 value node
/// \param[in] res_mgr Resource manager that saves the value node
/// \param[in] v Given int64 value
/// \return The pointer handle of the value node
MIND_C_API ValueHandle MSMakeValueInt64(ResMgrHandle res_mgr, const __INT64_TYPE__ v);

/// \brief Create and copy elements inside ValueTuple to input arryay [elements].
/// \param[in] res_mgr Resource manager that saves the copys
/// \param[in] value  ValueTuple
/// \param[in] elements   The given array that supposes to be large enough to hold the all the elements in value
/// \return Error code that indicate whether the functions executed sucessfully
MIND_C_API STATUS MSGetValueTuple(ResMgrHandle res_mgr, const ValueHandle value, ValueHandle elements[]);

/// \brief Return number of elements in the given ValueTuple
/// \param[in] value the given ValueTuple
/// \return number of elements
MIND_C_API size_t MSGetValueTuplenNum(const ValueHandle value);

/// \brief return boolean value of the given boolean value node
/// \param[in] value the given boolean value node
/// \param[in] error records Error code that indicate whether the functions executed sucessfully
/// \return boolean value in the given value node
MIND_C_API bool MSGetValueBool(const ValueHandle value, STATUS *error);

/// \brief copy the string value from the given string value node to given char array
/// \param[in] value the given string value node
/// \param[in] des the given char array
/// \param str_size as long as possible string copy size ; must <= char array size
/// \return Error code that indicate whether the functions executed sucessfully
MIND_C_API STATUS MSGetValueString(const ValueHandle value, char *des, const size_t str_size);

/// \brief return float value of the given float value node
/// \param[in] value the given float value node
/// \param[in] error records Error code that indicate whether the functions executed sucessfully
/// \return float value in the given value node
MIND_C_API float MSGetValueFloat(const ValueHandle value, STATUS *error);

/// \brief return UInt8 value of the given UInt8 value node
/// \param[in] value the given UInt8 value node
/// \param[in] error records Error code that indicate whether the functions executed sucessfully
/// \return UInt8 value in the given value node
MIND_C_API __UINT8_TYPE__ MSGetValueUInt8(const ValueHandle value, STATUS *error);

/// \brief return Int8 value of the given Int8 value node
/// \param[in] value the given Int8 value node
/// \param[in] error records Error code that indicate whether the functions executed sucessfully
/// \return Int8 value in the given value node
MIND_C_API __INT8_TYPE__ MSGetValueInt8(const ValueHandle value, STATUS *error);

/// \brief return Int16 value of the given Int16 value node
/// \param[in] value the given Int16 value node
/// \param[in] error records Error code that indicate whether the functions executed sucessfully
/// \return Int16 value in the given value node
MIND_C_API __INT16_TYPE__ MSGetValueInt16(const ValueHandle value, STATUS *error);

/// \brief return Int32 value of the given Int32 value node
/// \param[in] value the given Int32 value node
/// \param[in] error records Error code that indicate whether the functions executed sucessfully
/// \return Int32 value in the given value node
MIND_C_API __INT32_TYPE__ MSGetValueInt32(const ValueHandle value, STATUS *error);

/// \brief return Int64 value of the given Int64 value node
/// \param[in] value the given Int64 value node
/// \param[in] error records Error code that indicate whether the functions executed sucessfully
/// \return Int64 value in the given value node
MIND_C_API __INT64_TYPE__ MSGetValueInt64(const ValueHandle value, STATUS *error);

#ifdef __cplusplus
}
#endif
#endif  // MINDSPORE_CORE_MINDAPI_C_IR_VALUE_H_
