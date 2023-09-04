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

#include "plugin/device/ascend/hal/hardware/ge_graph_allocator.h"

namespace mindspore {
namespace device {
namespace ascend {
::ge::MemBlock *GeGraphAllocator::Malloc(size_t size) {
  auto addr = mem_manager_.MallocMemFromMemPool(size, false);
  MS_EXCEPTION_IF_NULL(addr);
  auto mem_block = new ge::MemBlock(*this, addr, size);
  return mem_block;
}
::ge::MemBlock *GeGraphAllocator::MallocAdvise(size_t size, void *addr) {
  (void)addr;
  return Malloc(size);
}
void GeGraphAllocator::Free(::ge::MemBlock *block) {
  MS_EXCEPTION_IF_NULL(block);
  mem_manager_.FreeMemFromMemPool(block->GetAddr());
  delete block;
}
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
