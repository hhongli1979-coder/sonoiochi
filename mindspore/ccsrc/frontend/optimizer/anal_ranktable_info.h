/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_ANAL_RANKTABLE_INFO_H_
#define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_ANAL_RANKTABLE_INFO_H_

#include "ir/func_graph.h"
#include "frontend/optimizer/anal_comm_op_info.h"

namespace mindspore {
/* namespace to support opt */
namespace opt {
using TopoInfo = std::unordered_map<std::string, RankList>;
using OperatorInfo = std::map<std::string, GlobalCommGrpInfo>;

bool AnalyzeRankTableForReassign(std::unordered_map<std::string, std::vector<std::int16_t>> &pod_rankList_map);
bool GenerateRankTableByReassign(std::unordered_map<std::string, std::vector<std::int16_t>> assignResult);

}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_ANAL_COMM_OP_INFO_H_