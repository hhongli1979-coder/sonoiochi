/**
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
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

#include <algorithm>
#include <map>
#include <vector>
#include <string>
#include <iostream>
#include "base/float16.h"
#include "base/bfloat16.h"
#include "utils/log_adapter.h"
#include "mindapi/base/type_id.h"
#include "ir/tensor.h"

constexpr size_t kFloat32Size = 4;
constexpr size_t kFloat64Size = 8;
constexpr size_t kUint1NumPerByte = 8;

namespace mindspore {
typedef enum DbgDataType : unsigned int {
  DT_UNDEFINED = 0,
  // Basic types.
  DT_BOOL = 1,  // bool

  DT_INT8 = 2,   // int8_t
  DT_INT16 = 3,  // int16_t
  DT_INT32 = 4,  // int32_t
  DT_INT64 = 5,  // int64_t

  DT_UINT8 = 6,   // uint8_t
  DT_UINT16 = 7,  // uint16_t
  DT_UINT32 = 8,  // uint32_t
  DT_UINT64 = 9,  // uint64_t

  DT_FLOAT16 = 10,  // float 16
  DT_FLOAT32 = 11,  // float 32
  DT_FLOAT64 = 12,  // float 64

  DT_STRING = 13,  // string
  DT_TENSOR = 14,  // tensor
  DT_GRAPH = 15,   // graph

  // list type
  DT_BOOLS = 16,  // list of bool

  DT_INTS8 = 17,   // list of int8_t
  DT_INTS16 = 18,  // list of int16_t
  DT_INTS32 = 19,  // list of int32_t
  DT_INTS64 = 20,  // list of int64_t

  DT_UINTS8 = 21,   // list of uint8_t
  DT_UINTS16 = 22,  // list of uint16_t
  DT_UINTS32 = 23,  // list of uint32_t
  DT_UINTS64 = 24,  // list of uint64_t

  DT_FLOATS16 = 25,  // list of float16
  DT_FLOATS32 = 26,  // list of float32
  DT_FLOATS64 = 27,  // list of float64

  DT_STRINGS = 28,  // list of string
  DT_TENSORS = 29,  // list of tensor
  DT_GRAPHS = 30,   // list of graph

  DT_TUPLE = 31,  // tuple
  DT_LIST = 32,   // list
  DT_DICT = 33,   // dictionary

  // other types
  DT_NONE = 34,      // None
  DT_SYM_INST = 35,  // Symbolic Key Instance

  // type related type
  DT_BASE_INT = 36,    // type generic int
  DT_BASE_UINT = 37,   // type generate unsigned int
  DT_BASE_FLOAT = 38,  // type generate float
  DT_TYPE = 39,        // type type
  DT_ANY = 40,         // type any
  DT_REFKEY = 41,      // type refkey
  DT_REF = 42,         // type ref

  // bfloat type
  DT_BFLOAT16 = 46,   // bfloat16
  DT_BFLOATS16 = 47,  // list of bfloat16

  // quant type
  DT_INT4 = 48,

  // slice type
  DT_SLICE = 49,

  DT_UINT1 = 50  // uint1
} DbgDataType;

class TensorData {
 public:
  TensorData() : slot_(0), execution_order_(-1) {}

  TensorData(const TensorData &obj);

  TensorData &operator=(const TensorData &other);

  ~TensorData() { DeleteDataPtr(); }

  void DeleteDataPtr() noexcept;

  std::string GetName() const { return this->name_; }

  std::string GetTimeStamp() const { return this->time_stamp_; }

  size_t GetSlot() const { return this->slot_; }

  int GetExecutionOrder() const { return this->execution_order_; }

  void SetExecutionOrder(int execution_order) { this->execution_order_ = execution_order; }

  void SetName(const std::string &name) { this->name_ = name; }

  void SetTimeStamp(const std::string &time_stamp) { this->time_stamp_ = time_stamp; }

  void SetTensor(const mindspore::tensor::TensorPtr &out_tensor) { this->tensor_ptr_ = out_tensor; }

  void SetFormat(const std::string &format) { this->format_ = format; }

  std::string GetFormat() { return this->format_; }

  void SetSlot(size_t slot) { this->slot_ = slot; }

  const char *GetDataPtr() const { return this->data_ptr_; }

  void SetDataPtr(char *data_ptr) { this->data_ptr_ = data_ptr; }

  uint64_t GetNumElements() const;

  uint64_t GetByteSize() const { return this->size_; }

  void SetByteSize(uint64_t size) { this->size_ = size; }

  std::vector<int64_t> GetShape() const { return this->shape_; }

  void SetShape(const std::vector<int64_t> &shape) { this->shape_ = shape; }

  unsigned int GetIteration() const { return this->iteration_; }

  void SetIteration(unsigned int iteration) { this->iteration_ = iteration; }

  unsigned int GetPrevIteration() const { return this->prev_iteration_; }

  void SetPrevIteration(unsigned int prev_iteration) { this->prev_iteration_ = prev_iteration; }

  unsigned int GetDeviceId() const { return this->device_id_; }

  void SetDeviceId(unsigned int device_id) { this->device_id_ = device_id; }

  unsigned int GetRootGraphId() const { return this->root_graph_id_; }

  void SetRootGraphId(unsigned int root_graph_id) { this->root_graph_id_ = root_graph_id; }

  DbgDataType GetType() const { return this->data_type_; }

  std::string GetTypeString() const;

  void SetType(TypeId type) { ConvertMsToDbgType(type); }

  void SetType(const std::string &type_name) { ConvertStringToDbgType(type_name); }

  bool GetIsOutput() const { return this->is_output_; }

  void SetIsOutput(bool is_output) { this->is_output_ = is_output; }

  void ConvertMsToDbgType(TypeId type);

  bool ConvertNpyStringToDbgType(const std::string &type_name);

  void ConvertStringToDbgType(const std::string &type_name);

 private:
  char *data_ptr_{nullptr};                           // pointer to the pre-allocated memory
  uint64_t size_{0};                                  // size_ in bytes
  DbgDataType data_type_{DbgDataType::DT_UNDEFINED};  // internal debugger type
  float data_type_size_{0.};
  std::vector<int64_t> shape_;
  std::string name_;
  uint64_t slot_;
  unsigned int iteration_{0};
  unsigned int prev_iteration_{0};
  unsigned int device_id_{0};
  unsigned int root_graph_id_{0};
  bool is_output_{true};
  int execution_order_{-1};
  std::string time_stamp_;
  const float INT4_SIZE = 0.5;
  std::string format_{""};
  mindspore::tensor::TensorPtr tensor_ptr_{nullptr};
};
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_DEBUG_TENSOR_DATA_H_
