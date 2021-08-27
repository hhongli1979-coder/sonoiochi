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
#ifndef MINDSPORE_MINDSPORE_LITE_TOOLS_CONVERTER_SPARSIFIER_SPARSIFIER_H_
#define MINDSPORE_MINDSPORE_LITE_TOOLS_CONVERTER_SPARSIFIER_SPARSIFIER_H_
#include <map>
namespace mindspore::opt {
enum SparsifyType {
  SparsifyType_SPARSIFY_NONE = 0,
  SparsifyType_PostTrainingSparsify = 1,
  SparsifyType_TrainingSparsify = 2
};
struct PostSparsifyConfig {
  std::map<std::string, std::string> image_paths_;
  std::map<std::string, float> image_total_cnt_;
  float batch_count_{10.0f};
  float epoch_num_{50.0f};
};
}  // namespace mindspore
#endif //MINDSPORE_MINDSPORE_LITE_TOOLS_CONVERTER_SPARSIFIER_SPARSIFIER_H_
