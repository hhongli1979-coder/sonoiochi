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

// #include "frontend/optimizer/ranktable_rearrangement.h"
// #include <string>
// #include <vector>
// #include <map>
// #include <set>
// #include <unordered_map>

// namespace mindspore {
// namespace opt {
// std::map<std::string, std::int8_t> CreateSuperNodMapByTopoInfo(std::map<std::string, RankList>> topo_info) {
//   std::map<std::string, std::int8_t> super_node_map;
//   for (const auto &super_node : topo_info) {
//     super_node_map[super_node.first] = super_node.second.size();
//   }
//   return super_node_map;
// }

// RankList CreateRankListByTopoInfo(std::map<std::string, RankList>> topo_info) {
//   RankList rank_list;
//   for (const auto &super_node : topo_info) {
//     rank_list.insert(rank_list.end(), super_node.second.begin(), super_node.second.end());
//   }
//   std::set<int> s(rank_list.begin(), rank_list.end());
//   if (s.size() != rank_list.size()) {
//     LOG(ERROR) << "Exist repeat rand id.";
//   }
//   return rank_list;
// }

// std::map<std::string, CommOperator> CreateOperatorMap(std::map<std::string, GlobalCommGrpInfo> all_comm_grp_info, RankList all_rank_list) {
//   std::map<std::string, CommOperator> operator_map;
//   for (const auto &comm_grp_info : all_comm_grp_info) {
//     CommOperator operator(comm_grp_info.first, comm_grp_info.second);
//     if (operator.communication_size_ == 1 || operator.communication_size_ == all_rank_list.size()) {
//       continue;
//     }
//     operator_map[comm_grp_info.first] = operator;

//     for (const auto &rank_list : operator.communication_domain_) {
//       for (const auto &rank : rank_list) {
//         std::vector<int>::iterator it;
//         it = find(all_rank_list.begin(), all_rank_list.end(), rank);
//         if (it == all_rank_list.end()) {
//           LOG(ERROR) << "rand not in rank list.";
//         }
//       }
//     }
//   }
//   return operator_map;
// }

// std::map<std::string, RankList> AbstractSolve::version_v1() {
//   if (operator_map_.empty()) {
//     AssignRankIdByOrder();
//     return assign_result_;
//   }
//   AddVar();
//   AddConstraint();
//   AddObjective();
//   SolveModel();
//   return assign_result_;
// }

// void AbstractSolve::AddVar() {
//   for (const auto &rank : rank_list_) {
//     for (const auto &super_node : super_node_map_) {
//       std::string var_idx = std:format("{}-{}", rank, super_node.first);
//       var_x_[rank][super_node.first] = cp_model.NewBoolVar().WithName(var_idx);
//     }
//   }
// }

// void AbstractSolve::AddConstraint() {
//   // one rank id match one npu
//   for (const auto &rank : rank_list_) {
//     cp_model.AddEquality(std::accumulate(var_x_[rank].begin(), var_x_[rank].end(), 0, 
//                           [](BoolVar total, std::pair<std::string, BoolVar> &p) 
//                           {return total + p.second}), 1)
//   }

//   // each super node capacity
//   for (const auto &super_node : super_node_map_) {
//     cp_model.AddEquality(std::accumulate(var_x_.begin(), var_x_.end(), 0, 
//                           [](BoolVar total, std::pair<int8_t, std::map<std::string, BoolVar>> &p) 
//                           {return total + p.second[super_node.first]}), super_node.second)
//   }

//   // add hint
//   RankList rank_list = rank_list_;
//   for (const auto &super_node : super_node_map_) {
//     int8_t node_capacity = super_node.second;
//     while(node_capacity) {
//       cp_model.AddHint(var_x_[rank_list.begin][super_node.first], 1);
//       node_capacity--;
//       rank_list.erase(rank_list.begin());
//     }
//   } 
// }

// void AbstractSolve::AddMin(RankList comm_group, IntVar min_num) {
//   std::map<std::string, BoolVar> superNodeIsAssign;
//   for (const auto &super_node : super_node_map_) {
//     superNodeIsAssign[super_node.first] = cp_model.NewBoolVar().WithName("temp_bool");
//     LinearExpr sum_tp_num = 0;
//     for (const auto &rank: comm_group) {
//       sum_tp_num += var_x_[rank][super_node.first];
//       cp_model.AddGreaterOrEqual(superNodeIsAssign[super_node.first], var_x_[rank][super_node.first]);
//     }
//     cp_model.AddLessOrEqual(superNodeIsAssign[super_node.first], sum_tp_num);
//     cp_model.AddLessOrEqual(min_num, sum_tp_num).OnlyEnforceIf(superNodeIsAssign[super_node.first]);
//   }
// }

// void AbstractSolve::AddObjective() {
//   int8_t rank_num = rank_list_.size();
//   std::vector<LinearExpr> objective_list;

//   for (const auto &operator : operator_map_) {
//     CommOperator op = operator.second();
//     int8_t commGroupSize = op.getCommGroupSize();
//     const Domain domain(1, commGroupSize);
//     IntVar min_num = cp_model.NewIntVar(domain);
//     for (const auto &rankList : op.getCommGroupDomain()) {
//       AddMin(rankList, min_num);
//     }
//     LinearExpr operator_objective = op.getCommGroupVolume * min_num * (rank_num / op.getCommGroupSize);
//     objective_list.push_back(operator_objective);
//   }

//   cp_model.Maximize(std::accumulate(objective_list.begin(), objective_list.end(), 0));
// }

// void AbstractSolve::AssignRankIdBySolveResult(const CpSolverResponse response) {
//   for (const auto &rank : rank_list_) {
//     for (const auto &super_node : super_node_map_) { 
//       if (SolutionIntegerValue(response, std:format("{}-{}", rank, super_node.first)) == 1) {
//         assign_result_[super_node.first].push_back(rank);
//         break;
//       }
//     }
//   }
// }

// void AbstractSolve::AssignRankIdByOrder() {
//   RankList rank_list = rank_list_;
//   for (const auto &super_node : super_node_map_) {
//     for (int8_t i = 0; i < super_node.second; i++) {
//       assign_result_[super_node.first].push_back(rank_list.begin());
//       rank_list.erase(rank_list.begin());
//     }
//   }
// }

// void AbstractSolve::SolveModel() {
//   // Solving part.
//   Model model;
//   // Sets a time limit
//   SatParameters parameters;
//   parameters.set_max_time_in_seconds(max_time_in_seconds_);
//   model.Add(NewSatParameters(parameters));
//   const CpSolverResponse response = SolveCpModel(cp_model.Build(), &model);
//   if (response.status() == CpSolverStatus::OPTIMAL ||
//       response.status() == CpSolverStatus::FEASIBLE) {
//     AssignRankIdBySolveResult(response);
//   } else {
//     LOG(INFO) << "No solution found.";
//     AssignRankIdByOrder();
//   }
// }

// void DeduplicateVector(RankList &rankid_list) {
//   std::set<int16_t> unique_elems(rankid_list.begin(), rankid_list.end());
//   rankid_list.assign(unique_elems.begin(), unique_elems.end());
// }

// void ZipAccelerate::GenerateOldNewRankidMap(CommOperator &op) {
//   std::unordered_map<int16_t, int16_t> old_new_rankid_map;
//   std::unordered_map<int16_t, RankList> new_old_rankid_map;
//   const std::vector<RankList> &comm_domains = op.GetCommGroupDomains();

//   for (size_t new_rankid = 0; new_rankid < comm_domains.size(); new_rankid++) {
//     const RankList &domain = comm_domains[new_rankid];
//     new_old_rankid_map[new_rankid] = domain;
//     for (int16_t old_rankid : domain) {
//       old_new_rankid_map[old_rankid] = new_rankid;
//     }
//   }
//   old_new_rankid_map_list_.push_back(old_new_rankid_map);
//   new_old_rankid_map_list_.push_back(new_old_rankid_map);
// }

// void ZipAccelerate::MapperValueDiv(SuperNodeMap &super_node_map, int16_t div) {
//   for (const auto& pair : super_node_map) {
//     const std::string &super_node_id = pair.first;
//     std::int16_t super_node_size = pair.second;
//     super_node_map[super_node_id] = super_node_size / div;
//   }
// }

// bool ZipAccelerate::IsCanZip(std::vector<CommOperator> &sorted_op_list, SuperNodeMap &super_node_map) {
//   CommOperator op = sorted_op_list.back();

//   for (auto &pair : super_node_map) {
//     int16_t &super_node_size = pair.second;
//     int16_t comm_grp_size = op.GetCommGroupSize();
//     if (super_node_size % comm_grp_size != 0) {
//       return false;
//     }
//   }

//   int16_t total_rankid_num = 0;
//   const std::vector<RankList>& comm_domains = op.GetCommGroupDomains();
//   for (auto &domain : comm_domains) {
//     RankList rankid_list = domain;
//     DeduplicateVector(rankid_list);
//     total_rankid_num += rankid_list.size();
//   }
//   RankList rankid_list;
//   for (auto &domain : comm_domains) {
//     for (int16_t rankid : domain) {
//       rankid_list.push_back(rankid);
//     }
//   }
//   DeduplicateVector(rankid_list);
//   if (total_rankid_num != (int16_t)rankid_list.size()) {
//     return false;
//   }
//   return true;
// }

// bool CommOperatorCompare(const CommOperator& op1, const CommOperator& op2) {
//   return op1.GetCommGroupVolume() < op2.GetCommGroupVolume();
// }

// void ZipAccelerate::StartZip(SuperNodeMap &super_node_map, RankList &rankid_list,
//                              OperatorMap &operator_map) {
//   std::vector<CommOperator> op_list;

//   for (const auto& pair : operator_map) {
//     const CommOperator &comm_op = pair.second;
//     op_list.push_back(comm_op);
//   }
//   std::sort(op_list.begin(), op_list.end(), CommOperatorCompare);

//   while ((op_list.size() > 0) && IsCanZip(op_list, super_node_map)) {
//     CommOperator op = op_list.back(); // get operators that can be compressible.
//     op_list.pop_back();
//     zip_operator_list_.push_back(op);
//     MapperValueDiv(super_node_map, op.GetCommGroupSize()); // compress super_node_map.
//     GenerateOldNewRankidMap(op);
//     std::unordered_map<int16_t, int16_t> old_new_rankid_map = old_new_rankid_map_list_.back();

//     std::set<int16_t> new_rankid_set;
//     for (int16_t old_rankid : rankid_list) {
//       new_rankid_set.insert(old_new_rankid_map[old_rankid]);
//     }
//     rankid_list.assign(new_rankid_set.begin(), new_rankid_set.end());
    
//     std::set<RankList> comm_domain_set;
//     for (auto &op : op_list) {
//       for (auto &comm_domain : op.GetCommGroupDomains()) {
//         RankList temp;
//         for (int16_t old_rankid : comm_domain) {
//           temp.push_back(old_new_rankid_map[old_rankid]);
//         }
//         comm_domain_set.insert(temp);
//       }
//       op.SetCommGroupDomains(comm_domain_set);
//     }
//   }

//   operator_map.clear();
//   for (auto &op : op_list) {
//     if (((op.GetCommGroupDomains().back()).size() == 1) ||
//         ((op.GetCommGroupDomains().back()).size() == rankid_list.size())) {
//       continue;
//     }
//     operator_map[op.GetOpId()] = op;
//   }
//   std::sort(rankid_list.begin(), rankid_list.end());
// }

// void ZipAccelerate::StartUnzip(AssignResult &assign_res) {
//   while (new_old_rankid_map_list_.size() > 0) {
//     std::unordered_map<int16_t, RankList> new_old_rankid_map = new_old_rankid_map_list_.back();
//     new_old_rankid_map_list_.pop_back();
//     for (auto &pair : assign_res) {
//       const std::string &super_node_id = pair.first;
//       const RankList &rankid_list = pair.second;
//       RankList res_rank_list;
//       for (int16_t rankid : rankid_list) {
//         RankList old_rankid_list = new_old_rankid_map[rankid];
//         DeduplicateVector(old_rankid_list);
//         res_rank_list.insert(res_rank_list.end(), old_rankid_list.begin(), old_rankid_list.end());
//       }
//       std::sort(res_rank_list.begin(), res_rank_list.end());
//       assign_res[super_node_id] = res_rank_list;
//     }
//   }
// }
// } // namespace opt
// } // namespace mindspore