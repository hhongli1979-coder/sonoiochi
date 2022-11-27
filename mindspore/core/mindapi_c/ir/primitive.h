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

#include "stdlib.h"
#include "mindapi_c/base/macros.h"
#include "mindapi_c/ir/context.h"
#include "mindapi_c/ir/value.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef void *PrimitiveHandle;

/// \brief Create primitive with the given name.
///
/// \param[in] res_mgr Resource manager that saves the value node.
/// \param[in] name The primitive name.
///
/// \return The pointer handle of the created primitive.
MIND_C_API PrimitiveHandle MSPrimitiveCreate(ResMgrHandle res_mgr, const char *name);

/// \brief Get name of the primitive.
///
/// \param[in] primitive The primitive node.
/// \param[in] str_buf The array to contain the characters.
/// \param[in] buf_size The size of the array.
///
/// \return Error code that indicate whether the functions executed sucessfully.
MIND_C_API STATUS MSPrimitiveGetName(const PrimitiveHandle primitive, char *str_buf, size_t buf_size);

/// \brief Add attribute to primitive.
///
/// \param[in] primitive The primitive node.
/// \param[in] name The attribute name.
/// \param[in] attr The attribute value.
///
/// \return Error code that indicate whether the functions executed sucessfully.
MIND_C_API STATUS MSPrimitiveAddAttr(const PrimitiveHandle primitive, const char *name, const ValueHandle attribute);

/// \brief Erase attribute to the primitive attribute map.
///
/// \param[in] primitive The primitive node.
/// \param[in] name The attribute name.
///
/// \return Error code that indicate whether the functions executed sucessfully.
MIND_C_API STATUS MSPrimitiveEraseAttr(const PrimitiveHandle primitive, const char *name);

/// \brief Get attribute value by name.
///
/// \param[in] res_mgr Resource manager that saves the value node.
/// \param[in] primitive The primitive node.
/// \param[in] name the attribute name.
///
/// \return The value of the attribute, null if attribute name not found.
MIND_C_API ValueHandle MSPrimitiveGetAttr(ResMgrHandle res_mgr, const PrimitiveHandle primitive, const char *name);

/// \brief Check If Primitive has an attribute with then given name.
///
/// \param[in] primitive The primitive node.
/// \param[in] name The attribute name.
/// \param[in] error records Error code that indicate whether the functions executed sucessfully.
///
/// \return True if there is an attribute with the given name, otherwise false.
MIND_C_API bool MSPrimitiveHasAttr(const PrimitiveHandle primitive, const char *name, STATUS *error);

#ifdef __cplusplus
}
#endif
#endif  // MINDSPORE_CORE_MINDAPI_C_IR_PRIMITIVE_H_
