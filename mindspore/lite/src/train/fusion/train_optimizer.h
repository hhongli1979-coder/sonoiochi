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

#ifndef MINDSPORE_LITE_SRC_TRAIN_FUSION_TRAIN_OPTIMIZER_H_
#define MINDSPORE_LITE_SRC_TRAIN_FUSION_TRAIN_OPTIMIZER_H_

#include <vector>
#include "schema/inner/model_generated.h"
#include "include/errorcode.h"

namespace mindspore {
namespace lite {
struct LinkNode {
  std::vector<int> in_node_idx;
  std::vector<int> out_node_idx;
};

class TrainFusion {
 public:
  TrainFusion() = default;
  virtual ~TrainFusion() = default;
  virtual STATUS Run(schema::MetaGraphT *graph) = 0;
  STATUS SetInOutNode(schema::MetaGraphT *graph);

 public:
  std::vector<LinkNode> link_nodes_;
};

class TrainOptimizer {
 public:
  TrainOptimizer() = default;
  virtual ~TrainOptimizer();
  void AddPass(TrainFusion *train_fusion);
  STATUS Run(schema::MetaGraphT *graph);

 private:
  std::vector<TrainFusion *> fusion_passes_;
};
}  // namespace lite
}  // namespace mindspore

#endif  // MINDSPORE_LITE_SRC_TRAIN_FUSION_TRAIN_OPTIMIZER_H_
