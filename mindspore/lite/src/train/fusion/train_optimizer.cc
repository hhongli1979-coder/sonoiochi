/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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
#include "train/fusion/train_optimizer.h"
#include "src/common/log.h"
#include "src/common/utils.h"

namespace mindspore {
namespace lite {

STATUS TrainFusion::SetInOutNode(schema::MetaGraphT *graph) {
  MS_ASSERT(graph != nullptr);
  for (size_t i = 0; i < graph->nodes.size(); i++) {
    LinkNode in_out_node_index;
    auto input_index = graph->nodes.at(i)->inputIndex;
    auto output_index = graph->nodes.at(i)->outputIndex;
    for (size_t j = 0; j < graph->nodes.size(); j++) {
      if (i == j) {
        continue;
      }
      auto find_output_idxes = graph->nodes.at(j)->outputIndex;
      for (size_t k = 0; k < find_output_idxes.size(); k++) {
        if (IsContain(input_index, find_output_idxes[k])) {
          in_out_node_index.in_node_idx.push_back(j);
        }
      }
      auto find_input_index = graph->nodes.at(j)->inputIndex;
      for (size_t k = 0; k < find_output_idxes.size(); k++) {
        if (IsContain(output_index, find_input_index[k])) {
          in_out_node_index.out_node_idx.push_back(j);
        }
      }
    }
    link_nodes_.push_back(in_out_node_index);
  }
  return RET_OK;
}

TrainOptimizer::~TrainOptimizer() {
  for (auto pass : fusion_passes_) {
    if (pass != nullptr) {
      delete pass;
      pass = nullptr;
    }
  }
}

void TrainOptimizer::AddPass(TrainFusion *train_fusion) {
  if (train_fusion != nullptr) {
    fusion_passes_.emplace_back(train_fusion);
  }
}

STATUS TrainOptimizer::Run(schema::MetaGraphT *graph) {
  if (graph == nullptr) {
    return RET_ERROR;
  }
  bool is_not_changed = true;
  for (auto pass : fusion_passes_) {
    MS_ASSERT(pass != nullptr);
    auto status = pass->Run(graph);
    if (status != RET_OK && status != RET_NO_CHANGE) {
      MS_LOG(ERROR) << "run pass failed.";
      return RET_ERROR;
    } else {
      if (status == RET_OK) {
        is_not_changed = false;
      }
    }
  }
  return is_not_changed ? RET_NO_CHANGE : RET_OK;
}

}  // namespace lite
}  // namespace mindspore
