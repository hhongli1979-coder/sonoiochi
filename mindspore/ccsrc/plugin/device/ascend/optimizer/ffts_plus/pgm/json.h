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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTS_PLUS_PGM_JSON_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTS_PLUS_PGM_JSON_H_

#include <memory>
#include <fstream>

#include <nlohmann/json.hpp>

#include "plugin/device/ascend/optimizer/ffts_plus/pgm/graph.h"
#include "plugin/device/ascend/optimizer/ffts_plus/common/ffts_utils.h"

namespace nlohmann {

template <typename T>
struct adl_serializer<std::shared_ptr<T>> {
  static void to_json(
    json &j, const std::shared_ptr<T> &opt) {  // NOLINT because the nlohmann library force you to use the out reference
    if (opt) {
      j = *opt;
    } else {
      j = nullptr;
    }
  }
};

}  // namespace nlohmann

namespace mindspore::opt::pgm {

void to_json(nlohmann::json &j, const PreOptNode &node);    // NOLINT
void to_json(nlohmann::json &j, const PreOptGraph &graph);  // NOLINT
void to_json(nlohmann::json &j, const Tensor &t);           // NOLINT

}  // namespace mindspore::opt::pgm

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTS_PLUS_PGM_JSON_H_
