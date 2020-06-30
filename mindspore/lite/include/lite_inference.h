/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_INCLUDE_MS_LITE_INFERENCE_H
#define MINDSPORE_INCLUDE_MS_LITE_INFERENCE_H

#include <memory>
#include <vector>
#include <string>
#include "include/ms_tensor.h"
#include "mindspore/lite/src/context.h"
#include "mindspore/lite/schema/inner/ms_generated.h"

namespace mindspore::lite::inference {

class MS_API Session {
 public:
  Session() = default;

  static Session *CreateSession(mindspore::device::Context *context);

  virtual int CompileGraph(const mindspore::lite::GraphDef *graphdef) = 0;

  virtual std::vector<mindspore::inference::MSTensor *> RunGraph(
    const std::vector<mindspore::inference::MSTensor *> &inputs) = 0;

};

const mindspore::lite::GraphDef *LoadModel(const char *buf, size_t size);

}  // namespace mindspore::lite::inference
#endif  // MINDSPORE_INCLUDE_MS_LITE_INFERENCE_H
