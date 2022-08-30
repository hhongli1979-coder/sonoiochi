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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_DECOMPOSER_KRONECKER_EMBEDDING_H
#define MINDSPORE_LITE_TOOLS_CONVERTER_DECOMPOSER_KRONECKER_EMBEDDING_H

#define USE_DEPRECATED_API
#include "ir/func_graph.h"
namespace mindspore::lite::decomposer {
class KroneckerEmbeddingDecomposition {
 public:
  explicit KroneckerEmbeddingDecomposition(const FuncGraphPtr &func_graph) : func_graph_(func_graph) {}

  ~KroneckerEmbeddingDecomposition() = default;

  int Decomposition();

 private:
  FuncGraphPtr func_graph_;
};
}  // namespace mindspore::lite::decomposer
#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_DECOMPOSER_KRONECKER_EMBEDDING_H
