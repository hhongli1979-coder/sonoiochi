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

#include "frontend/optimizer/comm_op_attrs.h"
#include <unistd.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <cstring>
#include <memory>
#include <vector>
#include <string>
#include <algorithm>
#include <utility>
#include <set>
#include "frontend/optimizer/anal_comm_op_info.h"
#include "frontend/optimizer/anal_ranktable_info.h"
#include "frontend/parallel/ops_info/ops_utils.h"
#include "frontend/parallel/device_manager.h"
#include "include/common/utils/anfalgo.h"

namespace mindspore {
namespace opt {
void RankTableReassignAlg(int send_comm_pipe_fd[2], int send_comm_size_fd[2], int send_topo_pipe_fd[2],
                          int send_topo_size_fd[2], int receive_res_pipe_fd[2], int receive_res_size_fd[2]) {
  string reassign_rank_table_process = common::GetEnv("REASSIGN_RANK_TABLE_PROCESS");

  close(send_comm_pipe_fd[1]);
  close(send_comm_size_fd[1]);
  close(send_topo_pipe_fd[1]);
  close(send_topo_size_fd[1]);
  close(receive_res_pipe_fd[0]);
  close(receive_res_size_fd[0]);

  char send_comm_pipe_fd_str[10];
  char send_comm_size_fd_str[10];
  char send_topo_pipe_fd_str[10];
  char send_topo_size_fd_str[10];
  char receive_res_pipe_fd_str[10];
  char receive_res_size_fd_str[10];

  snprintf(send_comm_pipe_fd_str, sizeof(send_comm_pipe_fd_str), "%d", send_comm_pipe_fd[0]);
  snprintf(send_comm_size_fd_str, sizeof(send_comm_size_fd_str), "%d", send_comm_size_fd[0]);
  snprintf(send_topo_pipe_fd_str, sizeof(send_topo_pipe_fd_str), "%d", send_topo_pipe_fd[0]);
  snprintf(send_topo_size_fd_str, sizeof(send_topo_size_fd_str), "%d", send_topo_size_fd[0]);
  snprintf(receive_res_pipe_fd_str, sizeof(receive_res_pipe_fd_str), "%d", receive_res_pipe_fd[1]);
  snprintf(receive_res_size_fd_str, sizeof(receive_res_size_fd_str), "%d", receive_res_size_fd[1]);

  char* const args[] = {const_cast<char *>(reassign_rank_table_process.c_str()), send_comm_pipe_fd_str, send_comm_size_fd_str,
                        send_topo_pipe_fd_str, send_topo_size_fd_str, receive_res_pipe_fd_str, receive_res_size_fd_str, nullptr};
  if (execv(args[0], args) == -1) {
    MS_LOG(EXCEPTION) << "Child execv failed.";
  }
}

std::vector<char> SerializeTopo(const std::unordered_map<std::string, std::vector<uint16_t>>& map) {
  std::vector<char> data;

  for (const auto& pair : map) {
    size_t key_size = pair.first.size();
    data.insert(data.end(), reinterpret_cast<const char *>(&key_size), reinterpret_cast<const char *>(&key_size) + sizeof(key_size));
    data.insert(data.end(), pair.first.begin(), pair.first.end());

    size_t vec_size = pair.second.size();
    data.insert(data.end(), reinterpret_cast<const char *>(&vec_size), reinterpret_cast<const char *>(&vec_size) + sizeof(vec_size));
    data.insert(data.end(), reinterpret_cast<const char *>(pair.second.data()), reinterpret_cast<const char *>(pair.second.data()) + vec_size * sizeof(uint16_t));
  }
  return data;
}

std::unordered_map<std::string, std::vector<uint16_t>> DeSerializeTopo(const std::vector<char>& data, size_t serial_size) {
  std::unordered_map<std::string, std::vector<uint16_t>> map;
  size_t offset = 0; 

  while (offset < serial_size) {
    size_t key_size;
    std::memcpy(&key_size, data.data() + offset, sizeof(key_size));
    offset += sizeof(key_size);
    std::string key(data.data() + offset, key_size);
    offset += key_size;

    size_t vec_size;
    std::memcpy(&vec_size, data.data() + offset, sizeof(vec_size));
    offset += sizeof(vec_size);

    std::vector<uint16_t> value(vec_size);
    std::memcpy(value.data(), data.data() + offset, vec_size * sizeof(uint16_t));
    offset += vec_size * sizeof(uint16_t);

    map[key] = value;
  }
  return map;
}

std::vector<char> SerializeCommGrpInfo(const std::map<std::string, std::vector<std::pair<std::vector<uint16_t>, int64_t>>> &map) {
  std::vector<char> data;

  for (const auto& map_pair : map) {
    size_t key_size = map_pair.first.size();
    data.insert(data.end(), reinterpret_cast<const char *>(&key_size), reinterpret_cast<const char *>(&key_size) + sizeof(key_size));
    data.insert(data.end(), map_pair.first.begin(), map_pair.first.end());

    size_t vec_size = map_pair.second.size();
    data.insert(data.end(), reinterpret_cast<const char *>(&vec_size), reinterpret_cast<const char *>(&vec_size) + sizeof(vec_size));

    for (const auto& inner_pair : map_pair.second) {
      size_t inner_vec1_size = inner_pair.first.size();
      data.insert(data.end(), reinterpret_cast<const char *>(&inner_vec1_size), reinterpret_cast<const char *>(&inner_vec1_size) + sizeof(inner_vec1_size));
      data.insert(data.end(), reinterpret_cast<const char *>(inner_pair.first.data()), reinterpret_cast<const char *>(inner_pair.first.data()) + inner_vec1_size * sizeof(uint16_t));

      data.insert(data.end(), reinterpret_cast<const char *>(&inner_pair.second), reinterpret_cast<const char *>(&inner_pair.second) + sizeof(inner_pair.second));
    }
  }
  return data;
}

std::map<std::string, std::vector<std::pair<std::vector<uint16_t>, int64_t>>> DeSerializeCommGrpInfo(const std::vector<char>& data, size_t serial_size) {
  std::map<std::string, std::vector<std::pair<std::vector<uint16_t>, int64_t>>> map;
  size_t offset = 0;
  
  while (offset < serial_size) {
    size_t key_size;
    std::memcpy(&key_size, data.data() + offset, sizeof(key_size));
    offset += sizeof(key_size);
    std::string key(data.data() + offset, key_size);
    offset += key_size;

    size_t vec_size;
    std::memcpy(&vec_size, data.data() + offset, sizeof(vec_size));
    offset += sizeof(vec_size);

    std::vector<std::pair<std::vector<uint16_t>, int64_t>> value(vec_size);
    for (auto &inner_pair : value) {
      size_t inner_vec1_size;
      std::memcpy(&inner_vec1_size, data.data() + offset, sizeof(inner_vec1_size));
      offset += sizeof(inner_vec1_size);
      inner_pair.first.resize(inner_vec1_size);
      std::memcpy(inner_pair.first.data(), data.data() + offset, inner_vec1_size * sizeof(uint16_t));
      offset += inner_vec1_size * sizeof(uint16_t);

      std::memcpy(&inner_pair.second, data.data() + offset, sizeof(inner_pair.second));
      offset += sizeof(inner_pair.second);
    }
    map[key] = value;
  }
  return map;
}

void GenerateNewRankTbl(int send_comm_pipe_fd[2], int send_comm_size_fd[2], int send_topo_pipe_fd[2],
                        int send_topo_size_fd[2], int receive_res_pipe_fd[2], int receive_res_size_fd[2],
                        TopoInfo &pod_rankList_map) {
  close(send_comm_pipe_fd[0]);
  close(send_comm_size_fd[0]);
  close(send_topo_pipe_fd[0]);
  close(send_topo_size_fd[0]);
  close(receive_res_pipe_fd[1]);
  close(receive_res_size_fd[1]);
  size_t total_bytes_written = 0;
  ssize_t bytes_written = 0;
  size_t total_bytes_read = 0;
  ssize_t bytes_read = 0;

  std::vector<char> grp_info_serial = SerializeCommGrpInfo(g_all_rank_comm_grp_info);
  size_t comm_size = grp_info_serial.size();
  if ((write(send_comm_size_fd[1], &comm_size, sizeof(comm_size))) == -1) {
    MS_LOG(EXCEPTION) << "Write send_comm_size_fd failed.";
  }
  close(send_comm_size_fd[1]);
  total_bytes_written = 0;
  bytes_written = 0;
  while (total_bytes_written < comm_size) {
    bytes_written = write(send_comm_pipe_fd[1], grp_info_serial.data() + total_bytes_written, comm_size - total_bytes_written);
    if (bytes_written == -1) {
      MS_LOG(EXCEPTION) << "Write send_comm_pipe_fd failed.";
    }
    total_bytes_written += bytes_written;
  }
  close(send_comm_pipe_fd[1]);

  std::vector<char> topo_serial = SerializeTopo(pod_rankList_map);
  size_t topo_size = topo_serial.size();
  if (write(send_topo_size_fd[1], &topo_size, sizeof(topo_size)) == -1) {
    MS_LOG(EXCEPTION) << "Write send_topo_size_fd failed.";
  }
  close(send_topo_size_fd[1]);
  total_bytes_written = 0;
  bytes_written = 0;
  while (total_bytes_written < topo_size) {
    bytes_written = write(send_topo_pipe_fd[1], topo_serial.data() + total_bytes_written, topo_size - total_bytes_written);
    if (bytes_written == -1) {
      MS_LOG(EXCEPTION) << "Write send_topo_pipe_fd failed.";
    }
    total_bytes_written += bytes_written;
  }
  close(send_topo_pipe_fd[1]);
  
  size_t res_size = 0;
  if (read(receive_res_size_fd[0], &res_size, sizeof(res_size)) == -1) {
    MS_LOG(EXCEPTION) << "Read receive_res_size_fd failed.";
  }
  close(receive_res_size_fd[0]);
  std::vector<char>* reassign_res_serial = new std::vector<char>(16384);
  if (reassign_res_serial == nullptr) {
    MS_LOG(EXCEPTION) << "Malloc reassign_res_serial failed.";
  }
  total_bytes_read = 0;
  bytes_read = 0;
  while (total_bytes_read < res_size) {
    bytes_read = read(receive_res_pipe_fd[0], reassign_res_serial->data() + total_bytes_read, res_size - total_bytes_read);
    if (bytes_read == -1) {
      MS_LOG(EXCEPTION) << "Read receive_res_pipe_fd failed.";
    }
    total_bytes_read += bytes_read;
  }
  close(receive_res_pipe_fd[0]);
  size_t res_serial_size = total_bytes_read;
  TopoInfo reassign_res = DeSerializeTopo(*reassign_res_serial, res_serial_size);
  delete reassign_res_serial;

  // debug code
  std::cout << "reassign_res: " << std::endl;
  for (auto &super_pod : reassign_res) {
    std::string super_pod_id = super_pod.first;
    RankList rankid_list = super_pod.second;
    std::cout << "super pod id: " << super_pod_id << " rank id: ";
    for (unsigned int i = 0; i < rankid_list.size(); i++) {
      std::cout << rankid_list[i] << " ";
    }
    std::cout << std::endl;
  }

  if (!GenerateRankTableByReassign(reassign_res)) {
    MS_LOG(ERROR) << "Generate rankTable error.";
  }
}

void ReassignRankTable(TopoInfo &pod_rankList_map) {
  int send_comm_pipe_fd[2];
  int send_comm_size_fd[2];
  int send_topo_pipe_fd[2];
  int send_topo_size_fd[2];
  int receive_res_pipe_fd[2];
  int receive_res_size_fd[2];

  if (pipe(send_comm_pipe_fd) == -1 || pipe(send_comm_size_fd) == -1 || pipe(send_topo_pipe_fd) == -1 ||
      pipe(send_topo_size_fd) == -1 || pipe(receive_res_pipe_fd) == -1 || pipe(receive_res_size_fd) == -1) {
    MS_LOG(EXCEPTION) << "Pipe error.";
  }

  pid_t pid = fork();
  if (pid == -1) {
    MS_LOG(EXCEPTION) << "Fork failed.";
  }
  if (pid == 0) {
    RankTableReassignAlg(send_comm_pipe_fd, send_comm_size_fd, send_topo_pipe_fd,
                         send_topo_size_fd, receive_res_pipe_fd, receive_res_size_fd);
  } else {
    GenerateNewRankTbl(send_comm_pipe_fd, send_comm_size_fd, send_topo_pipe_fd,
                       send_topo_size_fd, receive_res_pipe_fd, receive_res_size_fd,
                       pod_rankList_map);
    wait(NULL);
  }
}

void CommOpAttrs(const FuncGraphPtr &graph) {
  if (parallel::g_device_manager == nullptr) {
    return;
  }
  MS_EXCEPTION_IF_NULL(graph);
  AnfNodePtr return_node = graph->get_return();
  MS_EXCEPTION_IF_NULL(return_node);
  std::vector<AnfNodePtr> all_nodes = DeepScopedGraphSearch(return_node);
  for (auto &node : all_nodes) {
    MS_EXCEPTION_IF_NULL(node);
    if (!node->isa<CNode>()) {
      continue;
    }
    auto primitive = GetCNodePrimitive(node);
    if (primitive == nullptr) {
      continue;
    }
    if (!common::AnfAlgo::IsCommunicationOp(node)) {
      continue;
    }
    auto comm_prim = common::AnfAlgo::GetCNodePrimitive(node);
    std::string group_name = "";
    if (comm_prim->HasAttr(parallel::GROUP)) {
      group_name = GetValue<std::string>(comm_prim->GetAttr(parallel::GROUP));
    }
    std::vector<uint16_t> rank_list = {};
    auto long_rank_list = parallel::g_device_manager->FindRankListByHashName(group_name);
    (void)std::transform(long_rank_list.begin(), long_rank_list.end(), std::back_inserter(rank_list),
                         [](int64_t d) -> unsigned int { return IntToUint(LongToInt(d)); });
    (void)comm_prim->AddAttr(kAttrGroupRankIds, MakeValue<std::vector<uint16_t>>(rank_list));

    bool is_opt_ranktbl = (common::GetEnv("ENABLE_OPT_RANKTABLE") == "1");
    if (is_opt_ranktbl == false) {
      return;
    }
    ExtractCommGrpInfo(rank_list, node);
  }
  ClassifyCommGrpInfo();
  GenerateAllRankAbstractCommGrp();
  
  TopoInfo pod_rankList_map;
  MS_LOG(INFO) << "start analyze rank table.";
  if (!AnalyzeRankTableForReassign(pod_rankList_map)) {
    MS_LOG(ERROR) << "analyze rankTable error.";
    return;
  } else {
    // debug code
    std::cout << "pod_rankList_map: " << std::endl;
    for (auto &super_pod : pod_rankList_map) {
      std::string super_pod_id = super_pod.first;
      RankList rank_list = super_pod.second;
      std::cout << "super pod id: " << super_pod_id << " rank id: ";
      for (unsigned int i = 0; i < rank_list.size(); i++) {
        std::cout << rank_list[i] << " ";
      }
      std::cout << std::endl; 
    }
    ReassignRankTable(pod_rankList_map);
  }
}
}  // namespace opt
}  // namespace mindspore
