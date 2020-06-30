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

#ifndef PREDICT_INCLUDE_CONTEXT_C_H_
#define PREDICT_INCLUDE_CONTEXT_C_H_

#include "cinclude/tensor.h"

namespace mindspore {
namespace predict_c {
enum CpuBindMode {
  MID_CPU = -1,   /**< bind mid cpu first */
  HIGHER_CPU = 1, /**< bind higher cpu first */
  NO_BIND = 0     /**< no bind */
};

typedef enum { DT_CPU, DT_GPU, DT_NPU } DeviceType;

///\brief NPUContext defined by MindSpore predict
typedef struct {
  int freq{3};
  int fmkType{0};
  int modelType{0};
  int deviceType{0};
  const char* modelName = "default";
} NPUContext;

///\brief DeviceContext defined by MindSpore predict
typedef struct {
  DeviceType type;
  NPUContext npuCtx;
} DeviceContext;

const size_t MAX_NAME_LEN = 128;

class Allocator;

///\brief Context defined by MindSpore predict
class MSPREDICT_API Context {
 public:
  ///\brief Constructor of MindSpore predict context using default value for parameters
  ///
  ///\return Instance of MindSpore predict context.
  Context();

  ///\brief Constructor of MindSpore predict context using input value for parameters
  ///
  ///\param[in] threadNum Define the threadNum during the runtime.
  ///\param[in] allocator Define the allocator for malloc.
  ///\param[in] deviceCtx Define device information during the runtime.
  Context(int threadNum, Allocator* allocator, DeviceContext deviceCtx);

  ///\brief Destructor of MindSpore predict context
  virtual ~Context();

 public:
  DeviceContext deviceCtx;
  int threadNum = 2;
  Allocator* allocator;
  CpuBindMode cpuBindMode = MID_CPU;
};
}  // namespace predict
}  // namespace mindspore

#endif  // PREDICT_INCLUDE_CONTEXT_H_
