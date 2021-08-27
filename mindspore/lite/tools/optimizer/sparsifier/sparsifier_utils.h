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
#ifndef MINDSPORE_MINDSPORE_LITE_TOOLS_OPTIMIZER_SPARSIFIER_SPARSIFIER_UTILS_H_
#define MINDSPORE_MINDSPORE_LITE_TOOLS_OPTIMIZER_SPARSIFIER_SPARSIFIER_UTILS_H_
#include <include/errorcode.h>
#include "sparsifier.h"
using mindspore::lite::STATUS;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::lite::RET_PARAM_INVALID;
namespace mindspore {
namespace opt {
constexpr size_t kMillisecondsBase = 10;
STATUS ParseConfigFile(std::string config_file_path, PostSparsifyConfig &post_sparsify_config);
void ParseEpochNum(PostSparsifyConfig &post_sparsify_config, std::string value);
void ParseBatchCount(PostSparsifyConfig &post_sparsify_config, std::string value);
void ParseImagePath(PostSparsifyConfig &post_sparsify_config, std::string raw_image_paths);
}  // namespace opt
}  // namespace mindspore

#endif //MINDSPORE_MINDSPORE_LITE_TOOLS_OPTIMIZER_SPARSIFIER_SPARSIFIER_UTILS_H_
