/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_ANAL_COMM_OP_INFO_H_
#define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_ANAL_COMM_OP_INFO_H_

#include "ir/func_graph.h"

namespace mindspore {
namespace opt {
using CommGrpCommVolume = int64_t;
using RankList = std::vector<uint16_t>;
using InputTensorShape = std::vector<int64_t>;
using OutputTensorShape = std::vector<int64_t>;
using InputTensor = std::pair<TypeId, InputTensorShape>;
using OutputTensor = std::pair<TypeId, OutputTensorShape>;
using InputOutputTensor = std::pair<InputTensor, OutputTensor>;
using CommGrpInfo = std::pair<RankList, InputOutputTensor>;
using GlobalCommGrpInfo = std::vector<std::pair<RankList, CommGrpCommVolume>>;

extern std::map<std::string, GlobalCommGrpInfo> g_all_rank_comm_grp_info;

void ExtractCommGrpInfo(RankList &rankid_list, AnfNodePtr &node);
void ClassifyCommGrpInfo();
void GenerateAllRankAbstractCommGrp();

enum CommKind : int {
  kMpComm,
  kDpComm,
  kEpComm,
  kEdpComm,
  kOtherComm
};

}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_ANAL_COMM_OP_INFO_H_