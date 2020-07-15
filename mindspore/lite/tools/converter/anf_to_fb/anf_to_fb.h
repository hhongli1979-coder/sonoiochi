/**
 * This is the C++ adaptation and derivative work of Myia (https://github.com/mila-iqia/myia/).
 *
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

#ifndef MINDSPORE_ANF_TO_FB_H
#define MINDSPORE_ANF_TO_FB_H

#include "schema/inner/model_generated.h"
#include "ir/func_graph.h"

namespace mindspore::lite {
//todo hangangqiang rename to anf_exporter and move into src
class AnfToFb {
 public:
  schema::MetaGraphT *Convert(const FuncGraphPtr &funcGraph);
  schema::MetaGraphT *Convert2(const FuncGraphPtr &funcGraph);
  void SetOpOutputNode(const std::vector<schema::TensorT *> &outputTensors, schema::MetaGraphT *graph,
                       schema::CNodeT *cnode);
  void SetOpInputNode(const CNodePtr &cnode, schema::MetaGraphT *subGraph, schema::CNodeT *fbNode);

 private:
  std::map<std::string, int> nodeIdMap;
  std::vector<schema::CNodeT *> graphInputNodes;
};

schema::MetaGraphT *RunAnfToFb(const FuncGraphPtr &funcGraph);
schema::MetaGraphT *RunAnfToFb2(const FuncGraphPtr &funcGraph);
}  // namespace mindspore::lite
#endif  // MINDSPORE_ANF_TO_FB_H
