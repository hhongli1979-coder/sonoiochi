/**
 * Copyright 2019-2023 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CORE_UTILS_MS_ALLOCATOR_H_
#define MINDSPORE_CORE_UTILS_MS_ALLOCATOR_H_

#include "include/api/register_allocator.h"
namespace mindspore {
static MsAllocator *GetAllocator();

void *MsAllocate(size_t size);

bool MsAllocateAlign(void **ptr, size_t align_size, size_t size_);

void MsDeallocate(void *ptr);

void MsDeallocateAlign(void *ptr);
}

#endif  // MINDSPORE_MS_ALLOCATOR_H
