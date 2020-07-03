/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#ifndef PREDICT_SRC_OPERATOR_CPU_INCLUDE_OP_BASE_H_
#define PREDICT_SRC_OPERATOR_CPU_INCLUDE_OP_BASE_H_

#include "cinclude/tensor.h"

using namespace mindspore::predict_c;

typedef Unique_ptr <Tensor> PTensor;
typedef const Vector<Tensor *> CTList;


#define UNIT 4
#define CAL_STEP 4
#define FP32_CAL_STEP 4


#define SIZE_OF_FLOAT (sizeof(float))
#define SIZE_OF_INT (sizeof(int))
#if USE_ARM
#define SIZE_OF_FLOAT16 (sizeof(float16))
#endif


#endif  // PREDICT_SRC_OPERATOR_CPU_INCLUDE_OP_BASE_H_