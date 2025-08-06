/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include <functional>
#include "plugin/res_manager/ascend/mem_manager/ascend_plugaable_mem_allocator.h"
#include "runtime/pipeline/pipeline.h"

namespace mindspore {
namespace device {
namespace ascend {
void EnablePlugaableAllocator(std::function<MallocFuncType> alloc_fn, std::function<FreeFuncType> free_fn) {
  runtime::Pipeline::Get().WaitForward();
  AscendMemoryPool::GetInstance().EnablePlugaableAllocator(alloc_fn, free_fn);
}

void DisablePlugaableAllocator() {
  runtime::Pipeline::Get().WaitForward();
  AscendMemoryPool::GetInstance().DisablePlugaableAllocator();
}

void RegPlugaableAllocator(py::module *m) {
  (void)m->def(
    "_enable_plugaable_allocator",
    [](uint64_t malloc_ptr, uint64_t free_ptr) {
      std::function<MallocFuncType> malloc_fn = reinterpret_cast<MallocFuncType *>(malloc_ptr);
      std::function<FreeFuncType> free_fn = reinterpret_cast<FreeFuncType *>(free_ptr);
      EnablePlugaableAllocator(malloc_fn, free_fn);
    },
    "Enable plugaable allocator.");
  (void)m->def("_disable_plugaable_allocator", &DisablePlugaableAllocator, "Disable plugaable allocator.");
}
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
