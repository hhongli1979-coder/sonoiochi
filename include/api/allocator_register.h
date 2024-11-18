/**
 * Copyright 2024 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef MINDSPORE_INCLUDE_API_ALLOCATOR_REGISTER_H_
#define MINDSPORE_INCLUDE_API_ALLOCATOR_REGISTER_H_
#include <stdio.h>
#include "include/api/visible.h"

#ifdef __cplusplus
extern "C" {
#endif
/// \brief Function pointer declaration for memory allocation interface
///
/// \param[in] size_t type, the number of bytes of memory requested.
///
/// \return void* type, pointing to the allocated memory.
typedef void *(*MSMalloc)(size_t);

/// \brief Function pointer declaration for memory free interface
///
/// \param[in] void* type, pointing to the memory to be freed.
///
/// \return void.
typedef void (*MSFree)(void *);

/// \brief Function pointer declaration for memory allocation interface of specify alignment
///
/// \param[in] void** type, stores the address of the allocated memory.
/// \param[in] size_t type, The alignment size.
/// \param[in] size_t type, the number of bytes of memory requested.
///
/// \return void.
typedef int (*MSMallocAlign)(void **, size_t, size_t);

/// \brief Function pointer declaration for aligned memory free interface
///
/// \param[in] void* type, pointing to the memory to be freed.
///
/// \return void.
typedef void (*MSFreeAlign)(void *);

/// \brief Register native malloc and free function
///
/// \param[in] malloc The function of the MSMalloc.
/// \param[in] free The function of the MSFree.
/// \param[in] malloc_align The function of the MSMallocAlign.
/// \param[in] free_align The function of the MSFreeAlign.
///
/// \return The result of register,0 represent success.
MS_API int RegisterMSAllocator(MSMalloc malloc, MSFree free, MSMallocAlign malloc_align, MSFreeAlign free_align);

#ifdef __cplusplus
}
#endif

#endif  // MINDSPORE_INCLUDE_API_ALLOCATOR_REGISTER_H_
