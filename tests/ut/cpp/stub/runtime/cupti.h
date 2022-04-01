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
#ifndef TESTS_UT_STUB_RUNTIME_INCLUDE_CUPTI_H_
#define TESTS_UT_STUB_RUNTIME_INCLUDE_CUPTI_H_

#include <cstdint>
#include "cuda_runtime_api.h"

#ifndef CUPTIAPI
#ifdef _WIN32
#define CUPTIAPI __stdcall
#else
#define CUPTIAPI
#endif
#endif

extern "C" {
typedef uint32_t CUpti_CallbackId;

typedef enum {
  CUPTI_ACTIVITY_KIND_INVALID = 0,
} CUpti_ActivityKind;

typedef struct {
  CUpti_ActivityKind kind;
} CUpti_Activity;

typedef struct {
} CUpti_CallbackData;

struct CUpti_Subscriber_st {};
typedef struct CUpti_Subscriber_st *CUpti_SubscriberHandle;
}

#endif  // TESTS_UT_STUB_RUNTIME_INCLUDE_CUPTI_H_
