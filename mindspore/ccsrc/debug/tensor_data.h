/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_DEBUG_TENSOR_DATA_H_
#define MINDSPORE_CCSRC_DEBUG_TENSOR_DATA_H_

#include <vector>
#include <string>
#include <cstring>
#include <iostream>
#include <memory>
#include "ir/tensor.h"
#include "ir/dtype.h"
#include "ir/dtype/type.h"

namespace mindspore {
class TensorData {
 private:
  std::string name;
  size_t slot;
  int execution_order;
  std::vector<int> host_shape;
  TypePtr host_type;
  int host_type_id;
  size_t size;
  std::shared_ptr<std::vector<uint8_t>> data;

 public:
  TensorData() : slot(0), execution_order(-1) {}

  TensorData(const TensorData &obj) {
    std::cout << "Copy Constructor" << std::endl;
    this->name = obj.name;
    this->execution_order = obj.execution_order;
    this->slot = obj.slot;
    this->host_shape = obj.host_shape;
    this->host_type = obj.host_type;
    this->host_type_id = obj.host_type_id;
    this->size = obj.size;
    this->data = obj.data;
  }

  ~TensorData() {}

  std::string GetName() { return this->name; }

  std::vector<int> GetHostShape() { return this->host_shape; }

  TypePtr GetHostType() { return this->host_type; }

  int GetHostTypeId() { return this->host_type_id; }

  size_t GetSize() { return this->size; }

  void *GetData() { return this->data->data(); }

  size_t GetSlot() { return this->slot; }

  int GetExecutionOrder() { return this->execution_order; }
  void SetDebuggerTensor(const int execution_order, const std::string name, const std::vector<int> host_shape,
                         const TypePtr host_type, const int host_type_id, const size_t size,
                         const std::shared_ptr<std::vector<uint8_t>> data, size_t slot) {
    this->execution_order = execution_order;
    this->name = name;
    this->host_shape = host_shape;
    this->host_type = host_type;
    this->host_type_id = host_type_id;
    this->size = size;
    this->data = data;
    this->slot = slot;
  }
};
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_DEBUG_TENSOR_DATA_H_
