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

#ifndef MSLITE_LLM_SRC_KERNEL_TYPE_H_
#define MSLITE_LLM_SRC_KERNEL_TYPE_H_

#include <stdint.h>

typedef float float32_t;
//typedef float float16_t;

// #if defined(ANDROID) || defined(__ANDROID__)
#if defined(__aarch64__)

/*
 * Import Arm Neon headers to support float16_t.
 */
#include <arm_neon.h>
#include <arm_fp16.h>


#define likely(x)       __builtin_expect(!!(x), 1)
#define unlikely(x)     __builtin_expect(!!(x), 0)


#endif

#endif //MSLITE_LLM_SRC_KERNEL_TYPE_H_
