/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_PS_SERVER_ADDR_STORAGE_H_
#define MINDSPORE_CCSRC_PS_SERVER_ADDR_STORAGE_H_

#include <map>
#include <string>
#include <vector>
#include <memory>
#include <typeinfo>
#include "ps/common/common.h"
#include "backend/kernel_compiler/kernel.h"

namespace mindspore {
namespace ps {
class AddrStorage {
 public:
  AddrStorage() = default;
  ~AddrStorage() = default;
  void AddAddr(const std::string &name, const AddressPtr &addr);
  template <typename T>
  void AddArray(std::unique_ptr<T[]> *array) {
    if (typeid(T) == typeid(int)) {
      auto int_arr = StaticCastUnqPtr<int, T>(array);
      AddInt32Array(&int_arr);
    } else if (typeid(T) == typeid(float)) {
      auto float_arr = StaticCastUnqPtr<float, T>(array);
      AddFloatArray(&float_arr);
    } else if (typeid(T) == typeid(size_t)) {
      auto uint64_arr = StaticCastUnqPtr<size_t, T>(array);
      AddUint64Array(&uint64_arr);
    } else if (typeid(T) == typeid(char)) {
      auto char_arr = StaticCastUnqPtr<char, T>(array);
      AddCharArray(&char_arr);
    } else {
      MS_LOG(ERROR) << "Type " << typeid(T).name() << " is not supported.";
    }
    return;
  }
  void AddInt32Array(std::unique_ptr<int[]> *array);
  void AddFloatArray(std::unique_ptr<float[]> *array);
  void AddUint64Array(std::unique_ptr<size_t[]> *array);
  void AddCharArray(std::unique_ptr<char[]> *array);
  template <typename T>
  AddressPtr GenNotWeightAddrPtr(size_t size) {
    std::unique_ptr<T[]> unique_data = std::make_unique<T[]>(size / sizeof(T));
    void *data = unique_data.get();
    AddArray<T>(&unique_data);
    AddressPtr addr = std::make_shared<kernel::Address>();
    addr->addr = data;
    addr->size = size;
    return addr;
  }
  AddressPtr GenWeightAddrPtr(const CNodePtr &kernel_node, size_t param_idx);
  std::map<std::string, AddressPtr> GetAllAddrs();

 private:
  // Storage for weight and not weight address with their names.
  std::map<std::string, AddressPtr> addrs_;
  std::vector<std::unique_ptr<float[]>> float_arrays_;
  std::vector<std::unique_ptr<int[]>> int32_arrays_;
  std::vector<std::unique_ptr<size_t[]>> uint64_arrays_;
  std::vector<std::unique_ptr<char[]>> char_arrays_;

  template <typename T, typename S>
  std::unique_ptr<T[]> StaticCastUnqPtr(std::unique_ptr<S[]> *array) {
    return std::unique_ptr<T[]>{reinterpret_cast<T *>(array->release())};
  }
};
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_SERVER_ADDR_STORAGE_H_
