/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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
#include "dbg_services.h"

  DbgServices::DbgServices() {
    std::cout << "cpp DbgServices object is created" << std::endl;
    debug_services = new DebugServices();
  }

  DbgServices::~DbgServices() {
    std::cout << "cpp DbgServices object is deleted" << std::endl;
    delete debug_services;
  }


  std::string DbgServices::GetVersion() {
    std::cout << "get version is called" << std::endl;
    return "1.0.0";
  }
  int32_t DbgServices::Initialize(std::string dump_folder_path) {
    std::cout << "cpp DbgServices initialize dump folder path " << dump_folder_path << std::endl;
    return 0;

  }

  int32_t DbgServices::AddWatchpoint(unsigned int id, std::map<std::string, std::vector<uint32_t>> watch_condition, std::vector<std::tuple<std::string, bool>> check_node_list, std::vector<parameter_t> parameter_list) {
    for (auto node : check_node_list) {
      for (auto parameter : parameter_list) {
        for (const auto [node_name, device_ids] : watch_condition) {
          for (const auto id : device_ids) {
          std::cout << "cpp DbgServices AddWatchpoint id " << id << ", node_name " << node_name << ", device id " << id << ", check_node " << std::get<0>(node) << " , " << std::get<1>(node) << ", parameter name " << parameter.name << ", parameter disabled " << parameter.disabled << ", parameter value " << parameter.value << ", parameter hit " << parameter.hit << ", parameter actual_value " << parameter.actual_value << std::endl;
	  }
	}
      }
    }

    //debug_services->AddWatchpoint(id, watch_condition, 0, check_node_list, parameter_list);

    return 0;
  }

  int32_t DbgServices::RemoveWatchpoint(unsigned int id) {
    std::cout << "cpp DbgServices RemoveWatchpoint id " << id << std::endl;
    return 0;
  }

  std::vector<watchpoint_hit_t> DbgServices::CheckWatchpoints(unsigned int iteration) {
    std::cout << "cpp DbgServices CheckWatchpoint iteration " << iteration << std::endl;
    return {};
  }

  std::vector<tensor_data_t> DbgServices::ReadTensors(std::vector<tensor_info_t> info) {
    for (auto i : info) {
      std::cout << "cpp DbgServices ReadTensor info name " << i.node_name << ", slot " << i.slot << ", iteration " << i.iteration << ", device_id " << i.device_id << std::endl;
    }
    return {};
  }

