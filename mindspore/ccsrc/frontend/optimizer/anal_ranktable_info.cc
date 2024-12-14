// /**
//  * Copyright 2024 Huawei Technologies Co., Ltd
//  *
//  * Licensed under the Apache License, Version 2.0 (the "License");
//  * you may not use this file except in compliance with the License.
//  * You may obtain a copy of the License at
//  *
//  * http://www.apache.org/licenses/LICENSE-2.0
//  *
//  * Unless required by applicable law or agreed to in writing, software
//  * distributed under the License is distributed on an "AS IS" BASIS,
//  * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//  * See the License for the specific language governing permissions and
//  * limitations under the License.
//  */
// #include "anal_ranktable_info.h"
// #include <iostream>
// #include <fstream>
// #include <string>
// #include <vector>
// #include <unordered_map>
// #include <set>
// #include "utils/file_utils.h"
// #include "frontend/parallel/step_parallel_utils.h"
// #include "include/common/utils/parallel_context.h"
// #include "nlohmann/json.hpp"

// namespace mindspore {
// namespace opt {

// std::unordered_map<std::string, std::string> g_server_pod_map;

// bool AnalyzeRankTableForReassign(std::unordered_map<std::string, std::vector<std::int16_t>> &pod_rankList_map) {
//   std::string rank_table_file_path = common::GetEnv("RANK_TABLE_FILE");

//   if (!rank_table_file_path.empty()) {

//     auto realpath = FileUtils::GetRealPath(rank_table_file_path.c_str());
//     if (!realpath.has_value()) {
//       MS_LOG(ERROR) << "Failed to get real path.";
//       return false;
//     }
//     std::ifstream jsonFile(realpath.value(), std::ifstream::in);
//     if (!jsonFile.is_open()) {
//       MS_LOG(ERROR)
//         << "Failed to open rank table file. This may be because the "
//            "path of rank table file is incorrect or the access of json file is not permitted.";
//       return false;
//     }

//     nlohmann::json rank_table_file_data;
//     rank_table_file_data = nlohmann::json::parse(jsonFile);
//     if (rank_table_file_data.is_null()) {
//       jsonFile.close();
//       MS_LOG(ERROR) << "Failed to read data from rank table file. Won't reassign rank id based on rank table file.";
//       return false;
//     }

//     for (const auto &super_pod : rank_table_file_data["supor_pod_list"]) {
//       std::string super_pod_id = super_pod["super_pod_id"];
//       for (const auto &server : super_pod["server_list"]) {
//         std::string server_id = server["server_id"];
//         g_server_pod_map[server_id] = super_pod_id;
//       }
//     }

//     std::unordered_map<std::int16_t, std::string> rank_pod_map;
//     for (const auto &server : rank_table_file_data["server_list"]) {
//       std::string server_id = server["server_id"];
//       for (const auto &device : server["device"]) {
//         std::string rand_id_s = device["rank_id"];
//         std::int16_t rank_id = std::stoi(rand_id_s);
//         rank_pod_map[rank_id] = g_server_pod_map[server_id];
//       }
//     }

//     auto parallel_context = parallel::ParallelContext::GetInstance();
//     MS_EXCEPTION_IF_NULL(parallel_context);
//     auto split_stage_num = parallel_context->pipeline_segment_split_num;
//     if (split_stage_num <= 0) {
//       MS_LOG(ERROR) << "The parameter 'split_stage_num' must be a positive number, but got the value : "
//                     << split_stage_num;
//       return false;
//     }
//     auto comm_info = GetCommInfo();
//     int64_t device_num = comm_info.device_num;
//     int64_t global_rank = comm_info.global_rank;
//     int64_t each_stage_device_num = device_num / split_stage_num;
//     for (int16_t i = 0; i < each_stage_device_num; i++) {
//       int64_t rank_id = global_rank + i;
//       std::string super_pod_id = rank_pod_map[rank_id];
//       pod_rankList_map[super_pod_id].push_back(rank_id);
//     }
//     jsonFile.close();
//     return true;
//   }
//   else {
//     MS_LOG(ERROR) << "Rank_table_file path is empty.";
//     return false;
//   }
// }

// bool GenerateRankTableByReassign(std::unordered_map<std::string, std::vector<std::int16_t>> assignResult){
//   std::string rank_table_file_path = common::GetEnv("NEW_RANK_TABLE_FILE");
//   if (!rank_table_file_path.empty()) {

//     auto realpath = FileUtils::GetRealPath(rank_table_file_path.c_str());
//     if (!realpath.has_value()) {
//       MS_LOG(ERROR) << "Failed to get real path.";
//       return false;
//     }
//     std::ifstream jsonFile(realpath.value(), std::ifstream::in);
//     if (!jsonFile.is_open()) {
//       MS_LOG(ERROR)
//         << "Failed to open rank table file. This may be because the "
//            "path of rank table file is incorrect or the access of json file is not permitted.";
//       return false;
//     }

//     nlohmann::json rank_table_file_data;
//     rank_table_file_data = nlohmann::json::parse(jsonFile);
//     if (rank_table_file_data.is_null()) {
//       MS_LOG(ERROR) << "Failed to read data from rank table file. Won't reassign rank id based on rank table file.";
//       return false;
//     }
    
//     std::unordered_map<std::string, std::int16_t> pod_rank_map;
//     for (const auto &pod : assignResult) {
//       std::string super_pod_id = pod.first;
//       pod_rank_map["super_pod_id"] = 0;
//     }

//     auto parallel_context = parallel::ParallelContext::GetInstance();
//     MS_EXCEPTION_IF_NULL(parallel_context);
//     auto split_stage_num = parallel_context->pipeline_segment_split_num;
//     if (split_stage_num <= 0) {
//       MS_LOG(ERROR) << "The parameter 'split_stage_num' must be a positive number, but got the value : "
//                     << split_stage_num;
//       return false;
//     }
//     auto comm_info = GetCommInfo();
//     int64_t device_num = comm_info.device_num;
//     int64_t global_rank = comm_info.global_rank;
//     int64_t each_stage_device_num = device_num / split_stage_num;
    
//     int64_t rank_idx;
//     for (auto &server : rank_table_file_data["server_list"]) {
//       std::string server_id = server["server_id"];
//       std::string super_pod_id = g_server_pod_map[server_id];
//       if (assignResult.find(super_pod_id) != assignResult.end()) {
//         for (auto &device : server["device"]) {
//           if (device["rank_id"] >= global_rank && device["rank_id"] < global_rank + each_stage_device_num) {
//             rank_idx = pod_rank_map[super_pod_id];
//             device["rank_id"] = assignResult[super_pod_id][rank_idx];
//             pod_rank_map[super_pod_id] += 1;
//           }
//         }
//       }
//     }
//     return true;
//   }
//   return false;
// }
// } // namespace opt
// } // namespace mindspore