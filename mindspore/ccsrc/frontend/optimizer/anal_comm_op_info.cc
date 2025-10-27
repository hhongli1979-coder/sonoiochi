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

#include "frontend/optimizer/anal_comm_op_info.h"
#include <memory>
#include <vector>
#include <string>
#include <algorithm>
#include <utility>
#include <set>
#include <unordered_map>
#include <iostream>
#include "include/common/utils/anfalgo.h"

namespace mindspore {
namespace opt {

std::map<std::string, CommGrpInfo> g_comm_grp_info;
std::map<std::string, GlobalCommGrpInfo> g_all_rank_comm_grp_info;

void ExtractCommGrpInfo(RankList &rankid_list, AnfNodePtr &node)
{
  int32_t stage_rank_num = std::stoi(common::GetEnv("STAGE_RANK_NUM"));
  int32_t stage_first_rank = std::stoi(common::GetEnv("STAGE_FIRST_RANK"));
  const std::string send_oper = "Send";
  const std::string receive_oper = "Receive";
  const std::string oper_name = node->fullname_with_scope();

  if ((oper_name.find(send_oper) != std::string::npos) || (oper_name.find(receive_oper) != std::string::npos)) {
    MS_LOG(INFO) << "no need to analyse \"Send\" or \"Receive\" operator communication group.";
    return;
  }
  if (rankid_list.size() >= (size_t)stage_rank_num) {
    MS_LOG(INFO) << "no need to analyse global communication group.";
    return;
  }
  for (auto &rankid : rankid_list) {
    if ((rankid < stage_first_rank) || (rankid >= stage_first_rank + stage_rank_num)) {
      MS_LOG(INFO) << "rankid is out of range, no need to analyse.";
      return;
    }
  }

  g_comm_grp_info[oper_name].first = rankid_list;
  g_comm_grp_info[oper_name].second.first.first = common::AnfAlgo::GetPrevNodeOutputInferDataType(node, 0);
  g_comm_grp_info[oper_name].second.first.second = common::AnfAlgo::GetPrevNodeOutputInferShape(node, 0);
  g_comm_grp_info[oper_name].second.second.first = common::AnfAlgo::GetOutputInferDataType(node, 0);
  g_comm_grp_info[oper_name].second.second.second = common::AnfAlgo::GetOutputInferShape(node, 0);
  return;
}

CommKind IdentifyCommKind(std::pair<std::string, CommGrpInfo> &comm_grp_info)
{
  const std::string all_to_all = "AlltoAll";
  RankList &rankid_list = comm_grp_info.second.first;
  int32_t rank_list_size = rankid_list.size();
  const std::string &operator_name = comm_grp_info.first;
  int32_t mp_parallel = std::stoi(common::GetEnv("MP_PARALLEL"));
  int32_t dp_parallel = std::stoi(common::GetEnv("DP_PARALLEL"));

  if (rank_list_size < 2) {
      return kOtherComm;
  }
  
  // Identify mp communication
  if ((rank_list_size == mp_parallel) && ((rankid_list[1] - rankid_list[0]) == 1)) {
    return kMpComm;
  }

  // In no expert parallel scene, identify dp communication
  if (common::GetEnv("EP_PARALLEL") == "") {
    if ((rank_list_size == dp_parallel) && ((rankid_list[1] - rankid_list[0]) == mp_parallel)) {
      return kDpComm;
    }
    return kOtherComm;
  }

  // In expert parallel scene, identify dp, ep and edp communication
  int32_t ep_parallel = std::stoi(common::GetEnv("EP_PARALLEL"));
  // When ep parallel is equal to dp parallel，
  // ep communication has the same pattern with dp communication.
  if (ep_parallel == dp_parallel) {
    if ((rank_list_size == dp_parallel) && ((rankid_list[1] - rankid_list[0]) == mp_parallel)) {
      if (operator_name.find(all_to_all) != std::string::npos) {
        return kEpComm;
      }
      return kDpComm;
    }
  }
  // When ep parallel less then dp parallel，
  // dp communication converts to ep communication and edp communication.
  if (ep_parallel < dp_parallel) {
    if ((rank_list_size == ep_parallel) && ((rankid_list[1] - rankid_list[0]) == mp_parallel) &&
        (operator_name.find(all_to_all) != std::string::npos)) {
      return kEpComm;
    }
    if ((rank_list_size == (dp_parallel / ep_parallel)) &&
        ((rankid_list[1] - rankid_list[0]) == (mp_parallel * ep_parallel))) {
      return kEdpComm;
    }
    if ((rank_list_size == dp_parallel) && ((rankid_list[1] - rankid_list[0]) == mp_parallel)) {
      return kDpComm;
    }
  }
  return kOtherComm;
}

size_t GetDtypeSize(TypeId type_id)
{
  const size_t bfloat16_size = 16;
  const size_t float16_size = 16;
  const size_t float32_size = 32;
  const size_t float64_size = 64;
  size_t default_dtype_size = 0;
  std::unordered_map<TypeId, size_t> dtype_size_map = {
    {kNumberTypeInt8, sizeof(int8_t)}, {kNumberTypeInt16, sizeof(int16_t)},
    {kNumberTypeInt32, sizeof(int32_t)}, {kNumberTypeInt64, sizeof(int64_t)},
    {kNumberTypeInt, sizeof(int)}, {kNumberTypeUInt8, sizeof(uint8_t)},
    {kNumberTypeUInt16, sizeof(uint16_t)}, {kNumberTypeUInt32, sizeof(uint32_t)},
    {kNumberTypeUInt64, sizeof(uint64_t)}, {kNumberTypeFloat, sizeof(float)},
    {kNumberTypeFloat16, float16_size}, {kNumberTypeFloat32, float32_size},
    {kNumberTypeFloat64, float64_size}, {kNumberTypeBFloat16, bfloat16_size},
    {kNumberTypeDouble, sizeof(double)}
  };

  if (dtype_size_map.find(type_id) == dtype_size_map.end()) {
    MS_LOG(ERROR) << "The dtype " << type_id << "can not be analysed.";
    return default_dtype_size;
  }
  return dtype_size_map[type_id];
}

CommGrpCommVolume CalculateCommGrpVolume(std::pair<std::string, CommGrpInfo> comm_grp_info)
{
  const std::string all_reduce = "AllReduce";
  const std::string all_gather = "AllGather";
  const std::string reduce_scatter = "ReduceScatter";
  const std::string all_to_all = "AlltoAll";
  int32_t micro_batch_num = std::stoi(common::GetEnv("MICRO_BATCH_NUM"));
  CommGrpCommVolume volume = 0;

  if (((comm_grp_info.first).find(all_reduce) == std::string::npos) &&
      ((comm_grp_info.first).find(reduce_scatter) == std::string::npos) &&
      ((comm_grp_info.first).find(all_to_all) == std::string::npos) &&
      ((comm_grp_info.first).find(all_gather) == std::string::npos)) {
    MS_LOG(ERROR) << "The operator name must be \"AllReduce\", \"AllGather\","
                  << "\"ReduceScatter\" or \"AllToAll\", but got the value : "
                  << comm_grp_info.first;
    return volume;
  }

  CommKind comm_kind = IdentifyCommKind(comm_grp_info);
  if (comm_kind == kOtherComm) {
    return volume;
  }
  if ((comm_kind == kMpComm) || (comm_kind == kEpComm)) {
    volume = micro_batch_num;
  } else if ((comm_kind == kDpComm) || (comm_kind == kEdpComm)) {
    volume = 1;
  }
  // Calculate communication volume by output tensor.
  if (comm_grp_info.first.find(all_gather) != std::string::npos) {
    TypeId output_tensor_dtype = comm_grp_info.second.second.second.first;
    int dtype_size = GetDtypeSize(output_tensor_dtype);
    OutputTensorShape output_tensor_shape = comm_grp_info.second.second.second.second;
    volume *= dtype_size;
    for (auto &s : output_tensor_shape) {
      volume *= s;
    }
    return volume;
  }
  // CalCulate communication volume by input tensor.
  TypeId input_tensor_dtype = comm_grp_info.second.second.first.first;
  int32_t dtype_size = GetDtypeSize(input_tensor_dtype);
  InputTensorShape input_tensor_shape = comm_grp_info.second.second.first.second;
  volume *= dtype_size;
  for (auto &s : input_tensor_shape) {
    volume *= s;
  }
  return volume;
}

void ClassifyCommGrpInfo()
{
  std::map<RankList, CommGrpCommVolume> classify_comm_grp_info;

  for (auto &comm_grp_info : g_comm_grp_info) {
    RankList &rankid_list = comm_grp_info.second.first;
    if (classify_comm_grp_info.find(rankid_list) != classify_comm_grp_info.end()) {
      classify_comm_grp_info[rankid_list] += CalculateCommGrpVolume(comm_grp_info);
    } else {
      classify_comm_grp_info[rankid_list] = CalculateCommGrpVolume(comm_grp_info);
    }
  }
  
  int32_t oper_kind = 0;
  for (auto &classify_grp_info : classify_comm_grp_info) {
    std::pair<RankList, CommGrpCommVolume> elem;
    GlobalCommGrpInfo global_comm_info;
    const RankList &rankid_list = classify_grp_info.first;
    CommGrpCommVolume volume = classify_grp_info.second;
    elem.first = rankid_list;
    elem.second = volume;
    global_comm_info.push_back(elem);
    const std::string oper_kind_name = "operator_kind_name_" + std::to_string(oper_kind);
    g_all_rank_comm_grp_info[oper_kind_name] = global_comm_info;
    oper_kind += 1;
  }
}

void GetRankListSegmentInfo(const RankList &rankid_list, int32_t fixed_step,
                            int32_t &segment_num, int32_t &segment_dist, int32_t &segment_size)
{
  segment_num = 0;  // segment num in a communication group
  segment_dist = 0; // the distance between first rank of two segment in a communication group 
  segment_size = 0; // the size of a segment in a communication group

  for (size_t i = 1; i < rankid_list.size(); i++) {
    if (rankid_list[i] != rankid_list[i - 1] + fixed_step) {
      segment_num++;
    }
  }
  for (size_t i = 1; i < rankid_list.size(); i++) {
    if (rankid_list[i] != rankid_list[i - 1] + fixed_step) {
      segment_dist = rankid_list[i] - rankid_list[0];
      break;
    } else {
      segment_size++;
    }
  }
  segment_num += 1;
  segment_size += 1;
  return;
}

bool IsSegmentedIncreasing(const RankList &rankid_list, int32_t fixed_step)
{
  int32_t randomIncreasingCnt = 0;

  for (size_t i = 1; i < rankid_list.size(); i++) {
    if (rankid_list[i] != rankid_list[i - 1] + fixed_step) {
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

bool IsIncreasingByFixedStep(const RankList &rankid_list, int32_t fixed_step)
{
  for (size_t i = 1; i < rankid_list.size(); i++) {
    if (rankid_list[i] != rankid_list[i - 1] + fixed_step) {
      return false;
    }
  }
  return true;
}

bool FindExistCommGrpInfo(int16_t rankid, const std::string &comm_grp_name)
{
  int32_t i;
  GlobalCommGrpInfo &grp_info = g_all_rank_comm_grp_info[comm_grp_name];

  for (i = (int32_t)(grp_info.size()) - 1; i >= 0; i--) {
    const RankList &rankid_list = (grp_info[i]).first;
    if (find(rankid_list.begin(), rankid_list.end(), rankid) != rankid_list.end()) {
      break;
    }
  }
  if (i < 0) {
    return false;
  }
  return true;
}

void InferRankWhenIncreasingByFixedStep(const std::pair<string, GlobalCommGrpInfo> &grp_info, 
                                        int32_t stage_rank_num, int32_t stage_first_rank)
{
  const std::string &comm_grp_name = grp_info.first;
  const RankList &rankid_list = ((grp_info.second)[0]).first;
  int32_t fixed_step = rankid_list[1] - rankid_list[0];

  for (int16_t rankid = stage_first_rank; rankid < stage_first_rank + stage_rank_num; rankid++) {
    if (FindExistCommGrpInfo(rankid, comm_grp_name) == true) {
      continue;
    }
    std::pair<RankList, CommGrpCommVolume> new_grp_info;
    new_grp_info.second = ((grp_info.second)[0]).second;
    for (size_t i = 0; i < rankid_list.size(); i++) {
      int32_t partner_rank = rankid + i * fixed_step;
      if (stage_first_rank + stage_rank_num <= partner_rank) {
        break;
      }
      (new_grp_info.first).push_back(partner_rank);
    }
    g_all_rank_comm_grp_info[comm_grp_name].push_back(new_grp_info);
  }
}

void InferRankWhenSegmentedIncreasing(const std::pair<string, GlobalCommGrpInfo> &grp_info,
                                      int32_t stage_rank_num, int32_t stage_first_rank)
{
  const std::string &comm_grp_name = grp_info.first;
  const RankList &rankid_list = ((grp_info.second)[0]).first;
  int32_t fixed_step = rankid_list[1] - rankid_list[0];

  for (int16_t rankid = stage_first_rank; rankid < stage_first_rank + stage_rank_num; rankid++) {
    if (FindExistCommGrpInfo(rankid, comm_grp_name) == true) {
      continue;
    }
    std::pair<RankList, CommGrpCommVolume> new_grp_info;
    new_grp_info.second = ((grp_info.second)[0]).second;
    int32_t segment_num;
    int32_t segment_dist;
    int32_t segment_size;
    GetRankListSegmentInfo(rankid_list, fixed_step, segment_num, segment_dist, segment_size);
    for (int32_t i = 0; i < segment_num; i++) {
      for (int32_t j = 0; j < segment_size; j++) {
        int32_t partner_rank = rankid + i * segment_dist + j;
        if (stage_first_rank + stage_rank_num <= partner_rank) {
          break;
        }
        (new_grp_info.first).push_back(partner_rank);
      }
    }
    g_all_rank_comm_grp_info[comm_grp_name].push_back(new_grp_info);
  }
}

void InferAllRankAbstractCommGrp(const std::pair<string, GlobalCommGrpInfo> &grp_info,
                                 int32_t stage_rank_num, int32_t stage_first_rank)
{
  const RankList &rankid_list = ((grp_info.second)[0]).first;
  int32_t fixed_step = rankid_list[1] - rankid_list[0];

  // grp_info has already inferred，grp_info only has one global communication group.
  if (rankid_list.size() == (size_t)stage_rank_num) {
    return;
  }

  if (IsIncreasingByFixedStep(rankid_list, fixed_step) == true) {
    InferRankWhenIncreasingByFixedStep(grp_info, stage_rank_num, stage_first_rank);
  } else if (IsSegmentedIncreasing(rankid_list, fixed_step) == true) {
    InferRankWhenSegmentedIncreasing(grp_info, stage_rank_num, stage_first_rank);
  }
}

void GenerateAllRankAbstractCommGrp()
{
  int32_t stage_rank_num = std::stoi(common::GetEnv("STAGE_RANK_NUM"));
  int32_t stage_first_rank = std::stoi(common::GetEnv("STAGE_FIRST_RANK"));

  for (auto &grp_info : g_all_rank_comm_grp_info) {
    InferAllRankAbstractCommGrp(grp_info, stage_rank_num, stage_first_rank);
  }

  for (const auto& entry : g_all_rank_comm_grp_info) {
    std::cout << "oper_name is " << entry.first << std::endl;
    const auto &vec = entry.second;
    for (int i = 0; i < vec.size(); i++) {
        std::cout << "rank_id is " << i << std::endl;
        const auto &rank_list = vec[i].first;
        std::cout << "rank_list is " << std::endl;
        for (const auto rank : rank_list) {
            std::cout << rank << " ";
        }
        std::cout << std::endl;
        const auto& comm_colume = vec[i].second;
        std::cout << "comm colume is " << comm_colume << std::endl;
    }
  }
}
} // namespace opt
} // namespace mindspore