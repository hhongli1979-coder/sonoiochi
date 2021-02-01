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
    debug_services->SetDumpDir(dump_folder_path);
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


  std::string GetTensorFullName(tensor_info_t info) {
    std::string node_name = info.node_name;
    bool truncate = false;
    std::size_t  start_suffix = node_name.find_last_of(".");
    if(start_suffix != std::string::npos) {
      std::string suffix = node_name.substr(start_suffix+1);
      if(suffix == "bias" || suffix == "weight") {
        truncate = true;
      }
    }
    if (truncate) {
      // scopes in node name are seperated by '/'
      // use the name without scope if truncate is true
      std::size_t found = node_name.find_last_of("/");
      node_name = node_name.substr(found + 1);
    }
    return node_name + ":" + std::to_string(info.slot);
  }

  unsigned int GetTensorDeviceId(tensor_info_t info) {
    return info.device_id;
  }  

  unsigned int GetTensorIteration(tensor_info_t info) {
    return info.iteration;
  }

  unsigned int GetTensorSlot(tensor_info_t info) {
    return info.slot;
  }

  std::string GetTensorName(tensor_info_t info) {
    return info.node_name;
  }

  std::vector<tensor_data_t> DbgServices::ReadTensors(std::vector<tensor_info_t> info) {
    for (auto i : info) {
      std::cout << "cpp DbgServices ReadTensor info name " << i.node_name << ", slot " << i.slot << ", iteration " << i.iteration << ", device_id " << i.device_id << std::endl;
    }

    std::vector<std::string> name;
    std::vector<std::string> backend_name;
    std::vector<unsigned int> device_id;
    std::vector<unsigned int> iteration;
    std::vector<unsigned int> slot;
    std::vector<unsigned int> tensor_data;
    std::vector<std::shared_ptr<TensorData>> result_list;
    std::vector<tensor_data_t> tensors_read;

    std::transform(info.begin(), info.end(), std::back_inserter(backend_name), GetTensorFullName);
    std::transform(info.begin(), info.end(), std::back_inserter(name), GetTensorName);
    std::transform(info.begin(), info.end(), std::back_inserter(slot), GetTensorSlot);
    std::transform(info.begin(), info.end(), std::back_inserter(device_id), GetTensorDeviceId);
    std::transform(info.begin(), info.end(), std::back_inserter(iteration), GetTensorIteration);

    debug_services->ReadDumpedTensor(name, backend_name, slot, device_id, iteration, &result_list);

    for (auto result : result_list) {
      tensor_data_t tensor_data_item(result->GetDataPtr(), result->GetByteSize(),
                                     result->GetType(), result->GetShape());
      tensors_read.push_back(tensor_data_item);
    }
    return tensors_read;
  }
  

