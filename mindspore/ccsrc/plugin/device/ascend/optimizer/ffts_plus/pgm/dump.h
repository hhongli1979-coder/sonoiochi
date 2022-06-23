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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTS_PLUS_PGM_DUMP_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTS_PLUS_PGM_DUMP_H_

#include <fstream>
#include <vector>
#include <string>

#include <nlohmann/json.hpp>

#include "utils/file_utils.h"

#include "plugin/device/ascend/optimizer/ffts_plus/pgm/json.h"
#include "plugin/device/ascend/optimizer/ffts_plus/pgm/core.h"
#include "plugin/device/ascend/optimizer/ffts_plus/pgm/graph.h"
#include "plugin/device/ascend/optimizer/ffts_plus/common/ffts_utils.h"

namespace mindspore::opt::pgm {

std::string CreatePath(const std::initializer_list<std::string> &args);

// T must be json convertible;
template <typename T>
void pgm_dump(const T &t, const std::string &filename) {
  const auto maybe_path = FileUtils::CreateNotExistDirs("./pgm_dump", true);
  if (!maybe_path.has_value()) {
    MS_LOG(ERROR) << "Couldn't create the folder for the PGM dump";
    return;
  }

  const auto folder = maybe_path.value();
  const auto path = CreatePath({folder, filename + ".json"});
  MS_LOG(DEBUG) << "Path of the dump: " << path;
  nlohmann::json j = t;  // Transforming the struct to json
  std::ofstream output_file(path, std::ios::out | std::ios::trunc);
  if (!output_file.is_open()) {
    MS_LOG(ERROR) << "Couldn't open: " << path << " to dump the information in.";
    return;
  }
  output_file << j;
  MS_LOG(DEBUG) << "dump of " << path << " finished";
  output_file.close();
}

void dump_pog(const PreOptGraph &graph);
void dump_policies(const std::vector<Policy> &policies, const InputGraphId graph_id);

};  // namespace mindspore::opt::pgm

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTS_PLUS_PGM_DUMP_H_
