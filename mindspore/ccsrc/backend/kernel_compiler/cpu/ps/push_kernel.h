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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_PS_PUSH_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_PS_PUSH_KERNEL_H_

#include <vector>
#include <string>
#include <functional>
#include <algorithm>
#include "ps/worker.h"
#include "ps/util.h"
#include "backend/kernel_compiler/cpu/cpu_kernel.h"
#include "backend/kernel_compiler/cpu/cpu_kernel_factory.h"
#include "proto/ps.pb.h"
#include "ps/ps_context.h"
#include "ps/worker/worker.h"

namespace mindspore {
namespace kernel {
class PushKernel : public CPUKernel {
 public:
  PushKernel() : weight_full_name_("") {}
  ~PushKernel() override = default;

  // bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
  //             const std::vector<AddressPtr> &outputs) {
  //   if (outputs.size() != 1) {
  //     MS_LOG(EXCEPTION) << "Outputs size is " << outputs.size() << ", but PushKernel needs 1.";
  //   }
  //   std::vector<size_t> keys;
  //   std::vector<uintptr_t> addrs;
  //   std::vector<int64_t> sizes;
  //   for (auto input : inputs) {
  //     keys.push_back(key_);
  //     addrs.push_back(reinterpret_cast<uintptr_t>(input->addr));
  //     sizes.push_back(SizeToLong(input->size) / sizeof(T));
  //   }
  //   mindspore::ps::worker.Push(keys, addrs, sizes);
  //   auto ret = memcpy_s(outputs[0]->addr, outputs[0]->size, &key_, sizeof(size_t));
  //   if (ret != EOK) {
  //     MS_LOG(EXCEPTION) << "Lookup id memcpy failed.";
  //     return false;
  //   }
  //   return true;
  // }

  // void Init(const CNodePtr &kernel_node) {
  //   key_ = AnfAlgo::GetNodeAttr<size_t>(kernel_node, kAttrPsKey);
  //   auto optim_input_shapes =
  //     AnfAlgo::GetNodeAttr<std::vector<std::vector<int64_t>>>(kernel_node, "optim_input_shapes");
  //   auto only_shape_indices = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(kernel_node, "only_shape_indices");
  //   MS_LOG(INFO) << "Key " << key_ << " optimizer input shapes are:" << optim_input_shapes;
  //   MS_LOG(INFO) << "Only init shape indices are " << only_shape_indices;
  //   for (size_t i = 0; i < optim_input_shapes.size(); i++) {
  //     auto shape = optim_input_shapes[i];
  //     mindspore::ps::worker.SetOptimInputShapes(key_, shape);
  //     if (std::count(only_shape_indices.begin(), only_shape_indices.end(), i) == 0) {
  //       size_t size = sizeof(T);
  //       for (size_t j = 0; j < shape.size(); j++) {
  //         size *= LongToSize(shape[j]);
  //       }
  //       input_size_list_.push_back(size);
  //     }
  //   }

  //   output_size_list_.push_back(sizeof(size_t));
  //   return;
  // }

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
              const std::vector<AddressPtr> &outputs) {
    if (inputs.size() != param_names_.size()) {
      MS_LOG(ERROR) << "Launching Push kernel inputs size " << inputs.size() << " is not the same as param names size "
                    << param_names_.size();
      return false;
    }

    ps::PushMsg push_msg;
    push_msg.set_key(weight_full_name_);
    for (size_t i = 0; i < inputs.size(); i++) {
      auto kv = push_msg.add_kv();
      std::string name = param_names_[i];
      char *data = reinterpret_cast<char *>(inputs[i]->addr);
      kv->set_name(name);
      kv->set_value(data, inputs[i]->size);
    }

    uint32_t server_rank = index_ % server_num_;
    int ret = ps::Uworker::GetInstance().SendToServer(server_rank, push_msg.SerializeAsString());
    if (!ret) {
      MS_LOG(ERROR) << "Push send data to server " << server_rank << " failed.";
      return false;
    }
    return true;
  }

  void Init(const CNodePtr &kernel_node) {
    weight_full_name_ = AnfAlgo::GetNodeAttr<std::string>(kernel_node, kAttrPsKey);
    index_ = static_cast<uint32_t>(AnfAlgo::GetNodeAttr<int64_t>(kernel_node, kAttrIndex));
    MS_LOG(INFO) << "Weight full name as PS key " << weight_full_name_ << ", key count is " << index_;
    param_names_ = AnfAlgo::GetNodeAttr<std::vector<std::string>>(kernel_node, "param_names");
    MS_LOG(INFO) << "Push parameter names are " << param_names_;

    size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
    for (size_t i = 0; i < input_num; ++i) {
      auto shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, i);
      TypeId type = AnfAlgo::GetPrevNodeOutputInferDataType(kernel_node, i);
      size_t size = std::accumulate(shape.begin(), shape.end(), ps::GetTypeIdByte(type), std::multiplies<size_t>());
      input_size_list_.push_back(size);
    }
    output_size_list_.push_back(sizeof(size_t));

    server_num_ = ps::PSContext::instance()->server_num();
    return;
  }

  void InitKernel(const CNodePtr &kernel_node) { return; }

 private:
  uint32_t index_;
  std::string weight_full_name_;
  std::vector<std::string> param_names_;
  uint32_t server_num_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_PS_PUSH_KERNEL_H_
