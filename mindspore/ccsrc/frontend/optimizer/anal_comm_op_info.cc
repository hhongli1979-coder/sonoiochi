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

#include "frontend/optimizer/anal_comm_op_info.h"
#include <memory>
#include <vector>
#include <string>
#include <algorithm>
#include <utility>
#include <set>
#include "frontend/parallel/ops_info/ops_utils.h"
#include "frontend/parallel/device_manager.h"
#include "include/common/utils/anfalgo.h"
#include "include/utils/ms_utils.h"

namespace mindspore {
namespace opt {
using CommGrpCommVolume = int64_t;
using RankList = std::vector<unsigned int>;
using InputTensorShape = std::vector<int64_t>;
using OutputTensorShape = std::vector<int64_t>;
using InputTensor = std::pair<TypeId, InputTensorShape>;
using OutputTensor = std::pair<TypeId, OutputTensorShape>;
using InputOutputTensor = std::pair<InputTensor, OutputTensor>;
using CommGrpInfo = std::pair<RankList, InputOutputTensor>;
using GlobalCommGrpInfo = std::vector<std::pair<RankList, CommGrpCommVolume>>;

std::map<string, CommGrpInfo> g_comm_grp_info;
std::map<string, GlobalCommGrpInfo> g_all_rank_comm_grp_info;

void GetCommGrpInfo(std::vector<unsigned int> &rank_list, AnfNodePtr &node)
{
  g_comm_grp_info[node->fullname_with_scope()].first = rank_list;
  g_comm_grp_info[node->fullname_with_scope()].second.first.first = common::AnfAlgo::GetPrevNodeOutputInferDataType(node, 0);
  g_comm_grp_info[node->fullname_with_scope()].second.first.second = common::AnfAlgo::GetPrevNodeOutputInferShape(node, 0);
  g_comm_grp_info[node->fullname_with_scope()].second.second.first = common::AnfAlgo::GetOutputInferDataType(node, 0);
  g_comm_grp_info[node->fullname_with_scope()].second.second.second = common::AnfAlgo::GetOutputInferShape(node, 0);
  return;
}

void ClassifyCommGrp()
{
  /*std::set<RankList> ranklist_set;
  for (auto &comm_grp_info : g_comm_grp_info) {
    auto ret = ranklist_set.insert(comm_grp_info.second.first);
    if (ret.second == true) {
      g_comm_grp_classify.push_back(comm_grp_info.second.first);
    }
  }*/
  return;
}

void CalculateCommGrpVolume()
{
  return;
}

void GetRankListSegmentInfo(const vector<int> &rank_list, int fixed_step, 
                            int &segment_num, int &segment_dist, int &segment_size)
{
  segment_num = 0;
  segment_dist = 0;
  segment_size = 0;

  for (int i = 1; i < rank_list.size(); i++) {
    if (rank_list[i] != rank_list[i - 1] + fixed_step) {
      segment_num++;
    }
  }

  for (int i = 0; i < rank_list.size(); i++) {
    if (rank_list[i] != rank_list[i - 1] + fixed_step) {
      segment_dist = rank_list[i] - rank_list[0];
      break;
    } else {
      segment_size++;
    }
  }
  segment_num += 1;
  segment_size += 1;
  return;
}

bool IsSegmentedIncreasing(const vector<int> &rank_list, int fixed_step)
{
  int randomIncreasingCnt = 0;

  for (int i = 1; i < rank_list.size(); i++) {
    if (rank_list[i] != rank_list[i - 1] + fixed_step) {
      randomIncreasingCnt++;
      if (randomIncreasingCnt >= 2) {
        return false;
      }
    } else {
      randomIncreasingCnt = 0;
    }
  }
  return true;
}

bool IsIncreasingByFixedStep(const vector<int> &rank_list, int fixed_step)
{
  for (int i = 1; i < rank_list.size(); i++) {
    if (rank_list[i] != rank_list[i - 1] + fixed_step) {
      return false;      
    }
  }
  return true;
}

bool FindExistCommGrpInfo(int rank_id, std::pair<string, GlobalCommGrpInfo> &grp_info)
{
  int i;
  for (i = (grp_info.second).size() - 1; i >= 0; i--) {
    std::vector<int> &rank_list = (grp_info.second)[i];
    if (find(rank_list.begin(), rank_list.end(), rank_id) != rankList.end()) {
      break;
    }
  }
  if (i >= 0) {
    return true;
  }
  return false;
}

void InferRankWhenIncreasingByFixedStep(std::pair<string, GlobalCommGrpInfo> &grp_info, int stage_rank_num)
{
  const string &comm_grp_name = grp_info.first;
  RankList &rank_list = (grp_info.second)[0];
  int fixed_step = rank_list[1] - rank_list[0];

  for (int rank_id = 0; rank_id < stage_rank_num; rank_id++) {
    if (FindExistCommGrpInfo(rank_id, grp_info) == true) {
      continue;
    }
    std::pair<RankList, CommGrpCommVolume> new_grp_info;
    new_grp_info.second = grp_info.second;
    for (int i = 0; i < ranl_list.size(); i++) {
      int partner_rank = rank_id + i * fixed_step;
      if (stage_rank_num <= partner_rank) {
        break;
      }
      (new_grp_info.first).push_back(partner_rank);
    }
    g_all_rank_comm_grp_info[comm_grp_name].push_back(new_grp_info);
  }
}

void InferRankWhenSegmentedIncreasing(std::pair<string, GlobalCommGrpInfo> &grp_info, int stage_rank_num)
{
  const string &comm_grp_name = grp_info.first;
  RankList &rank_list = (grp_info.second)[0];
  int fixed_step = rank_list[1] - rank_list[0];

  for (int rank_id = 0; rank_id < stage_rank_num; rank_id++) {
    if (FindExistCommGrpInfo(rank_id, grp_info) == true) {
      continue;
    }
    std::pair<RankList, CommGrpCommVolume> new_grp_info;
    new_grp_info.second = grp_info.second;
    int segment_num;
    int segment_dist;
    int segment_size; 
    GetRankListSegmentInfo(rank_list, fixed_step, segment_num, segment_dist, segment_size);
    for (int i = 0; i < segment_num; i++) {
      for (int j = 0; j < segment_size; j++) {
        int partner_rank = rank_id + i * segment_dist + j;
        if (stage_rank_num <= partner_rank) {
          break;
        }
        (new_grp_info.first).push_back(partner_rank);
      }
      g_all_rank_comm_grp_info[comm_grp_name].push_back(new_grp_info);
    }
  }
}

void InferAllRankAbstractCommGrp(std::pair<string, GlobalCommGrpInfo> &grp_info, int stage_rank_num)
{
  RankList &rank_list = (grp_info.second)[0];
  int fixed_step = rank_list[1] - rank_list[0];

  if (rank_list.size() == stage_rank_num) { // grp_info has already inferred，grp_info only has one global communication group.
    return;
  }

  if (IsIncreasingByFixedStep(rank_list, fixed_step) == true) {
    InferRankWhenIncreasingByFixedStep(grp_info, stage_rank_num);
  } else if (IsSegmentedIncreasing(rank_list, fixed_step) == true) {
    InferRankWhenSegmentedIncreasing(grp_info, stage_rank_num);
  }
}

void GenerateAllRankAbstractCommGrp()
{
  int stage_rank_num = common::GetEnv("RANK_NUM");
  for (auto &global_grp_info : g_all_rank_comm_grp_info) {
    InferAllRankAbstractCommGrp(global_grp_info, stage_rank_num);
  }
}

} // namespace opt
} // namespace mindspore