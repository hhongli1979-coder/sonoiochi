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

#ifndef MINDSPORE_LITE_INCLUDE_REGISTRY_REGISTER_ALLOCATOR_H_
#define MINDSPORE_LITE_INCLUDE_REGISTRY_REGISTER_ALLOCATOR_H_

namespace mindspore {
class MsAllocator {
  virtual void *Allocate(size_t size) const = 0;
  virtual bool AllocateAlign(void **ptr, size_t align_size, size_t size) const = 0;
  virtual void Deallocate(void *ptr) const = 0;
  virtual void DeallocateAlign(void *ptr) const = 0;
};

void SetMsAllocator(MsAllocator *allocator);
}

#endif  // MINDSPORE_LITE_INCLUDE_REGISTRY_REGISTER_ALLOCATOR_H_
