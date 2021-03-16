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

#include "ps/server/addr_storage.h"
#include <utility>

namespace mindspore {
namespace ps {
void AddrStorage::AddAddr(const std::string &name, const AddressPtr &addr) {
  if (addrs_.count(name) != 0) {
    return;
  }
  addrs_[name] = addr;
}

void AddrStorage::AddFloatArray(std::unique_ptr<float[]> *array) { float_arrays_.push_back(std::move(*array)); }

void AddrStorage::AddInt32Array(std::unique_ptr<int[]> *array) { int32_arrays_.push_back(std::move(*array)); }

void AddrStorage::AddUint64Array(std::unique_ptr<size_t[]> *array) { uint64_arrays_.push_back(std::move(*array)); }

void AddrStorage::AddCharArray(std::unique_ptr<char[]> *array) { char_arrays_.push_back(std::move(*array)); }

AddressPtr AddrStorage::GenWeightAddrPtr(const CNodePtr &kernel_node, size_t param_idx) {
  RETURN_IF_NULL(kernel_node, nullptr);
  auto param_node =
    AnfAlgo::VisitKernelWithReturnType(AnfAlgo::GetInputNode(kernel_node, param_idx), 0).first->cast<ParameterPtr>();
  RETURN_IF_NULL(param_node, nullptr);
  auto param_tensor = param_node->default_param()->cast<tensor::TensorPtr>();
  RETURN_IF_NULL(param_tensor, nullptr);
  AddressPtr addr = std::make_shared<kernel::Address>();
  addr->addr = param_tensor->data_c();
  addr->size = param_tensor->data().nbytes();
  return addr;
}

std::map<std::string, AddressPtr> AddrStorage::GetAllAddrs() { return addrs_; }
}  // namespace ps
}  // namespace mindspore
