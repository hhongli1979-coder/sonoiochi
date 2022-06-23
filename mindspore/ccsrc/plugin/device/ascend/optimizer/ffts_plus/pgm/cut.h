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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTS_PLUS_PGM_CUT_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTS_PLUS_PGM_CUT_H_

#include <cstdint>
#include <vector>
#include <unordered_map>

#include "plugin/device/ascend/optimizer/ffts_plus/pgm/core.h"
#include "plugin/device/ascend/optimizer/ffts_plus/pgm/graph.h"

namespace mindspore::opt::pgm {

class CuttingSet;

struct Cut {
  PreOptNodeId node_id;
  //  by how many we want to cut the dimension
  std::vector<size_t> cut_value;
  // which dimension we cut
  std::vector<size_t> cut_type;
};
using CutOutput = std::unordered_map<PreOptNodeId, Cut>;

class CuttingAnalysis {
  size_t id_;
  PreOptNode &pre_opt_node_;

 public:
  /// \param id the id of the Analysis
  /// \param pre_opt_node NOT OPTIONAL, will raise an exception if null passed.
  CuttingAnalysis(size_t id, PreOptNode *pre_opt_node);

  bool IsReduceCutting(const CuttingSet &cutting_set) const;
  CuttingSet CuttingInference(CuttingSet cutting_set) const;  // TODO(samuelbt) out parameter or immutable function
};

class Cutting {
  uint32_t window_;
  uint32_t thread_;
  std::size_t tensor_id_;  // TODO(samuelbt) Reference/SharedPtr or id_ ?
  std::vector<Cut> all_cuts_;

  std::vector<Cut> GenerateAllCuts(uint32_t windows, uint32_t thread_size);

 public:
  Cutting(const Tensor &tensor, uint32_t windows, uint32_t thread);
  const std::vector<Cut> &GetAllCuts() const;
  std::size_t GetTensorId() const;
};
using Cutter = Algorithm<CutOutput, const PreOptGraph &>;

}  // namespace mindspore::opt::pgm
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTS_PLUS_PGM_CUT_H_
