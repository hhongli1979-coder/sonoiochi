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
#ifndef TESTS_UT_STUB_RUNTIME_INCLUDE_CURAND_H_
#define TESTS_UT_STUB_RUNTIME_INCLUDE_CURAND_H_

#include "cuda_runtime_api.h"

extern "C" {
typedef enum curandStatus {
  CURAND_STATUS_SUCCESS = 0,                      ///< No errors
  CURAND_STATUS_VERSION_MISMATCH = 100,           ///< Header file and linked library version do not match
  CURAND_STATUS_NOT_INITIALIZED = 101,            ///< Generator not initialized
  CURAND_STATUS_ALLOCATION_FAILED = 102,          ///< Memory allocation failed
  CURAND_STATUS_TYPE_ERROR = 103,                 ///< Generator is wrong type
  CURAND_STATUS_OUT_OF_RANGE = 104,               ///< Argument out of range
  CURAND_STATUS_LENGTH_NOT_MULTIPLE = 105,        ///< Length requested is not a multiple of dimension
  CURAND_STATUS_DOUBLE_PRECISION_REQUIRED = 106,  ///< GPU does not have double precision required by MRG32k3a
  CURAND_STATUS_LAUNCH_FAILURE = 201,             ///< Kernel launch failure
  CURAND_STATUS_PREEXISTING_FAILURE = 202,        ///< Preexisting failure on library entry
  CURAND_STATUS_INITIALIZATION_FAILED = 203,      ///< Initialization of CUDA failed
  CURAND_STATUS_ARCH_MISMATCH = 204,              ///< Architecture mismatch, GPU does not support requested feature
  CURAND_STATUS_INTERNAL_ERROR = 999              ///< Internal library error
} curandStatus_t;

struct curandContext {};

typedef struct curandContext *curandHandle_t;
}

#endif  // TESTS_UT_STUB_RUNTIME_INCLUDE_CURAND_H_
