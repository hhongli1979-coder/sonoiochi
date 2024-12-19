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

// #ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_RANKTABLE_REARRANGEMENT_H_
// #define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_RANKTABLE_REARRANGEMENT_H_

// #include <string>
// #include <vector>
// #include <map>
// #include <unordered_map>
// #include <set>
// #include "frontend/optimizer/anal_comm_op_info.h"
// #include "ortools/base/logging.h"
// #include "ortools/sat/cp_model.h"
// #include "ortools/sat/cp_model.pb.h"
// #include "ortools/sat/cp_model_solver.h"
// #include "ortools/sat/model.h"
// #include "ortools/sat/sat_parameters.pb.h"
// #include "ortools/util/sorted_interval_list.h"

// namespace mindspore {
// namespace opt {
// class CommOperator {
//  public:
//   CommOperator() {}
//   CommOperator(std::string operator_id, GlobalCommGrpInfo comm_group_info) {
//     op_id_ = operator_id;
//     for (const auto &each_group_info : comm_group_info) {
//       communication_volume_ = each_group_info.second;
//       communication_size_ = each_group_info.first.size();
//       communication_domains_.push_back(each_group_info.first);
//     }
//   }
//   CommOperator(const CommOperator& other) {
//     op_id_ = other.op_id_;
//     communication_volume_ = other.communication_volume_;
//     communication_domains_ = other.communication_domains_;
//   }
//   virtual ~CommOperator() = default;
  
//   CommOperator& operator=(const CommOperator& other) {
//     if (this != &other) {
//       op_id_ = other.op_id_;
//       communication_volume_ = other.communication_volume_;
//       communication_domains_ = other.communication_domains_;
//     }
//     return *this;
//   }

//   int64_t GetCommGroupVolume() const { return communication_volume_; }
//   int16_t GetCommGroupSize() const { return communication_size_; }
//   const std::string& GetOpId() const { return op_id_; }
//   const std::vector<RankList> GetCommGroupDomains() const { return communication_domains_; }
//   void SetCommGroupDomains(std::set<RankList> &comm_domain_set) { 
//     communication_domains_.assign(comm_domain_set.begin(), comm_domain_set.end());
//   }
  
//  private:
//   std::string op_id_;
//   int64_t communication_volume_ = 0;
//   int16_t communication_size_ = 0; // size of commuication group
//   std::vector<RankList> communication_domains_;
// };

// using SuperNodeMap = std::unordered_map<std::string, std::int16_t>;
// using OperatorMap = std::unordered_map<std::string, CommOperator>;
// using AssignResult = std::unordered_map<std::string, RankList>;

// class AbstractSolve {
//  public:
//   AbstractSolve(SuperNodeMap super_node_map, OperatorMap operator_map, RankList rankid_list) {
//     super_node_map_ = super_node_map;
//     rankid_list_ = rankid_list;
//     operator_map_ = operator_map;  
//   }
//   virtual ~AbstractSolve() = default;

//   std::map<std::string, RankList> version_v1();
//   void AddVar();
//   void AddConstraint();
//   //void AddMin(RankList comm_group, IntVar min_num);
//   void AddObjective();
//   //void AssignRankIdBySolveResult(const CpSolverResponse response);
//   void AssignRankIdByOrder();
//   void SolveModel();

//  private:
//   SuperNodeMap super_node_map_;
//   RankList rankid_list_;
//   OperatorMap operator_map_;
//   int8_t max_time_in_seconds_ = 30;
  //float16 out_side_ = 22.5; // bandwidth between super pod
  //float16 inner = 122.5; // bandwidth in super pod
  // AssignResult assign_result_;
  //std::map<int16_t, std::map<std::string, BoolVar>> var_x_;

  // ortools constraint programing optimization solver
  //CpModelBuilder cp_model;
// };

// class ZipAccelerate {
//   public:
//    ZipAccelerate();
//    virtual ~ZipAccelerate() = default;  
//    void StartZip(SuperNodeMap &super_node_map, RankList &rankid_list, OperatorMap &operator_map);
//    void StartUnzip(AssignResult &assign_res);
//    void GenerateOldNewRankidMap(CommOperator &op);
//    static void MapperValueDiv(SuperNodeMap &super_node_map, int16_t div);
//    static bool IsCanZip(std::vector<CommOperator> &sorted_op_list, SuperNodeMap &super_node_map);

//   private:
//    std::vector<CommOperator> zip_operator_list_;
//    std::vector<std::unordered_map<int16_t, int16_t>> old_new_rankid_map_list_;
//    std::vector<std::unordered_map<int16_t, RankList>> new_old_rankid_map_list_;
// };
// }  // namespace opt
// }  // namespace mindspore
// #endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_ANAL_COMM_OP_INFO_H_