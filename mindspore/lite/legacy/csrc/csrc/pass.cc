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

#include "csrc/pass.h"
#include "common_c/mslog.h"

namespace mindspore {
namespace predict_c {
PassManager::~PassManager() {
//  for (auto pass : graphPasses) {
//    if (pass != nullptr) {
//      delete (pass);
//    }
//  }
}

void PassManager::AddPass(GraphPass *graphPass) {
//  if (graphPass != nullptr) {
//    this->graphPasses.emplace_back(graphPass);
//  }
}

int PassManager::Run(SubGraph *graph, const SubGraphDef *subGraphDef, const InnerContext *ctx) {
//  int ret;
//  for (auto pass : this->graphPasses) {
//    ret = pass->Run(graph, subGraphDef, ctx);
//    if (ret != RET_OK && ret != RET_NO_CHANGE) {
//      MS_LOGE("Run GraphPass failed");
//      return ret;
//    }
//  }
  return RET_OK;
}
}  // namespace predict_c
}  // namespace mindspore
