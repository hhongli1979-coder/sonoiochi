/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#ifndef LITE_SPARSIFIER_H
#define LITE_SPARSIFIER_H

#include <unordered_map>
#include <utility>
#include <memory>
#include "ir/func_graph.h"
#include "tools/converter/converter_flags.h"

namespace mindspore::lite::sparsify {
enum SparsifyType {
  SparsifyType_SPARSIFY_NONE = 0,
  SparsifyType_PostTrainingSparsify = 1,
  SparsifyType_TrainingSparsify = 2
};

class Sparsifier {
 public:
  explicit Sparsifier(FuncGraphPtr graph) : funcGraph(std::move(graph)) {}

  virtual ~Sparsifier() = default;

  virtual int DoSparsify(FuncGraphPtr func_graph) = 0;

  mindspore::lite::converter::Flags flags;

 protected:
  FuncGraphPtr funcGraph = nullptr;
};
} // namespace mindspore::lite::sparsify
#endif //LITE_SPARSIFIER_H
