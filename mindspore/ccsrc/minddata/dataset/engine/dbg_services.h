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
#ifndef MINDSPORE_CCSRC_DEBUG_DBG_SERVICES_H_
#define MINDSPORE_CCSRC_DEBUG_DBG_SERVICES_H_

#include <vector>
#include <string>
#include <memory>
#include <tuple>
#include <iostream>

namespace mindspore {

typedef struct parameter {
  parameter(std::string name, bool disabled, double value, bool hit, double actual_value) : name(name), disabled(disabled), value(value), hit(hit), actual_value(actual_value) { }
  std::string name;
  bool disabled;
  double value;
  bool hit;
  double actual_value;
} parameter_t;

typedef struct watchpoint_hit {
  watchpoint_hit(std::string name, uint32_t slot, int condition, uint32_t watchpoint_id, std::vector<parameter_t> parameters, int32_t error_code, uint32_t device_id) : name(name), slot(slot), condition(condition), watchpoint_id(watchpoint_id), parameters(parameters), error_code(error_code), device_id(device_id) {}
  std::string name;
  uint32_t slot;
  int condition;
  uint32_t watchpoint_id;
  std::vector<parameter_t> parameters;
  int32_t error_code;
  uint32_t device_id;
} watchpoint_hit_t;

typedef struct tensor_info {
  tensor_info(std::string node_name, uint32_t slot, uint32_t iteration, uint32_t device_id) : node_name(node_name), slot(slot), iteration(iteration), device_id(device_id) {}
  std::string node_name;
  uint32_t slot;
  uint32_t iteration;
  uint32_t device_id;
} tensor_info_t;

typedef struct tensor_data {
  tensor_data(char *data_ptr, uint64_t data_size, int dtype, std::vector<int64_t> shape) : data_ptr(data_ptr), data_size(data_size), dtype(dtype), shape(shape) {}
  char *data_ptr;
  uint64_t data_size;
  int dtype;
  std::vector<int64_t> shape;
} tensor_data_t;

class DbgServices {
 public:
  DbgServices();

  ~DbgServices();

  int32_t Initialize(std::string dump_folder_path);


  int32_t AddWatchpoint(unsigned int id, unsigned int watch_condition, std::vector<std::tuple<std::string, bool>> check_node_list, std::vector<parameter_t> parameter_list, std::vector<uint32_t> device_id_list);

  int32_t RemoveWatchpoint(unsigned int id);

  std::vector<watchpoint_hit_t> CheckWatchpoints(unsigned int iteration);

  std::vector<tensor_data_t> ReadTensors(std::vector<tensor_info_t> info);

};
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_DEBUG_DBG_SERVICES_H_
