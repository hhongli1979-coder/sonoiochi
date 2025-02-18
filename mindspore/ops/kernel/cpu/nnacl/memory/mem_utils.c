/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "nnacl/memory/mem_utils.h"
#include <stdlib.h>

static NNACLMalloc malloc_ = malloc;
static NNACLFree free_ = free;
#if defined(_MSC_VER) || defined(_WIN32) || defined(_WIN64)
#include <errno.h>

static int CheckAlign(size_t align) {
  for (size_t i = sizeof(void *); i != 0; i *= 2) {
    if (align == i) {
      return 0;
    }
  }
  return EINVAL;
}

int posix_memalign(void **ptr, size_t align, size_t size) {
  if (CheckAlign(align)) {
    return EINVAL;
  }
  int saved_errno = errno;
  void *p = (void *)_aligned_malloc(size, align);
  if (p == NULL) {
    errno = saved_errno;
    return ENOMEM;
  }
  *ptr = p;
  return 0;
}
#endif
static NNACLMallocAlign malloc_align_ = posix_memalign;
static NNACLFreeAlign free_align_ = free;

int RegisterNnaclAllocator(NNACLMalloc malloc_func, NNACLFree free_func, NNACLMallocAlign malloc_align_func,
                           NNACLFreeAlign free_align_func) {
  if (malloc_func != NULL) {
    malloc_ = malloc_func;
  }
  if (free_func != NULL) {
    free_ = free_func;
  }
  if (malloc_align_func != NULL) {
    malloc_align_ = malloc_align_func;
  }
  if (free_align_func != NULL) {
    free_align_ = free_align_func;
  }
  return 0;
}

void *NNACLMemMalloc(size_t size) {
  if (malloc_ == NULL) {
    malloc_ = malloc;
  }
  return malloc_(size);
}

void NNACLMemFree(void *pointer) {
  if (free_ == NULL) {
    free_ = free;
  }
  free_(pointer);
}

int NNACLMemMallocAlign(void **pointer, size_t align_size, size_t size) {
  if (malloc_align_ == NULL) {
    malloc_align_ = posix_memalign;
  }
  return malloc_align_(pointer, align_size, size);
}

void NNACLMemFreeAlign(void *pointer) {
  if (free_align_ == NULL) {
    free_align_ = free;
  }
  free_align_(pointer);
}
