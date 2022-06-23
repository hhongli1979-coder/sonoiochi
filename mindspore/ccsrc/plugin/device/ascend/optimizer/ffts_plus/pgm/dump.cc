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

#include "plugin/device/ascend/optimizer/ffts_plus/pgm/dump.h"

#include "plugin/device/ascend/optimizer/ffts_plus/pgm/json.h"

namespace mindspore::opt::pgm {

std::string CreatePath(const std::initializer_list<std::string> &args) {
#if defined(_WIN32) || defined(_WIN64)
  const auto delimiter = '\\';
#else
  const auto delimiter = '/';
#endif
  std::string path;
  for (auto it = args.begin(); it != args.end(); ++it) {
    path += *it;
    if (std::next(it) != args.end()) {
      path += delimiter;  // at the end we don't add the delimiter
    }
  }
  return path;
}

// Write policies to a file
void dump_policies(const std::vector<Policy> &policies, const InputGraphId graph_id) {
  const auto filename = "pgm_policy_" + std::to_string(graph_id);
  pgm_dump(policies, filename);
}

// Dump the graph to the folder
void dump_pog(const PreOptGraph &graph) {
  const auto filename = "pgm_graph_" + std::to_string(graph.GetId());
  pgm_dump<PreOptGraph>(graph, filename);
}

};  // namespace mindspore::opt::pgm
