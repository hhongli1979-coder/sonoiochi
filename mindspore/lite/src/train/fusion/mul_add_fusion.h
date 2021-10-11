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

#ifndef MINDSPORE_LITE_SRC_TRAIN_FUSION_MUL_ADD_FUSION_H_
#define MINDSPORE_LITE_SRC_TRAIN_FUSION_MUL_ADD_FUSION_H_

#include <vector>
#include "src/train/fusion/train_optimizer.h"
#include "schema/inner/model_generated.h"

namespace mindspore {
namespace lite {
class MulAddFusion : public TrainFusion {
 public:
  MulAddFusion() = default;
  ~MulAddFusion() override = default;
  STATUS Run(schema::MetaGraphT *graph) override;

 private:
  STATUS DoFusion(schema::MetaGraphT *graph, int mul_index, int bias_index);
};
}  // namespace lite
}  // namespace mindspore

#endif  // MINDSPORE_LITE_SRC_TRAIN_FUSION_MUL_ADD_FUSION_H_
