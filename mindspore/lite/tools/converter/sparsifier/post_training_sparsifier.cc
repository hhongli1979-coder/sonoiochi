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

#include <fstream>
#include <numeric>
#include <thread>
#include <future>
#include "tools/converter/sparsifier/post_training_sparsifier.h"
#include "ir/func_graph_cloner.h"


using std::string;
using std::vector;

namespace mindspore::lite::sparsify {
PostTrainingSparsifier::PostTrainingSparsifier(FuncGraphPtr graph, std::string path) : Sparsifier(std::move(graph)) {
  MS_ASSERT(graph != nullptr);
  auto graph_cloner = Cloner();
  graph_cloner.AddClone(funcGraph, teacher_graph);
  graph_cloner.Run();
//  teacher_graph = std::make_unique<>()
}

PostTrainingSparsifier::~PostTrainingSparsifier() {
  delete teacher_session_;
  delete teacher_model_;
  delete student_session_;
  delete student_model_;
}

int PostTrainingSparsifier::DoSparsify(FuncGraphPtr func_graph) {
  return RET_OK;
}
}