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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_PS_PULL_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_PS_PULL_KERNEL_H_

#include <vector>
#include <string>
#include <functional>
#include "ps/worker.h"
#include "ps/util.h"
#include "backend/kernel_compiler/cpu/cpu_kernel.h"
#include "backend/kernel_compiler/cpu/cpu_kernel_factory.h"
#include "proto/ps.pb.h"
#include "ps/ps_context.h"
#include "ps/worker/worker.h"

namespace mindspore {
namespace kernel {
template <typename T>
class PullKernel : public CPUKernel {
 public:
  PullKernel() : weight_full_name_("") {}
  ~PullKernel() override = default;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &, const std::vector<AddressPtr> &) {
    ps::PullReqMsg pull_msg;
    pull_msg.set_key(weight_full_name_);

    std::string pull_rsp_data;
    uint32_t server_rank = index_ % server_num_;
    if (!ps::Uworker::GetInstance().SendToServerWithRsp(server_rank, pull_msg.SerializeAsString(), &pull_rsp_data)) {
      MS_LOG(ERROR) << "Pull weight from server " << server_rank << " failed.";
      return false;
    }

    ps::PullRspMsg pull_rsp_msg;
    pull_rsp_msg.ParseFromString(pull_rsp_data);
    int ret = memcpy_s(inputs[1]->addr, inputs[1]->size, const_cast<char *>(pull_rsp_msg.value().c_str()),
                       pull_rsp_msg.value().size());
    if (ret != 0) {
      MS_LOG(ERROR) << "memcpy_s error, errorno(" << ret << ")";
      return false;
    }
    return true;
  }

  void Init(const CNodePtr &kernel_node) {
    size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
    if (input_num != 2) {
      MS_LOG(ERROR) << "Input number is " << input_num << ", but Pull needs 2 inputs.";
      return;
    }
    weight_full_name_ = AnfAlgo::GetNodeAttr<std::string>(kernel_node, kAttrPsKey);
    index_ = static_cast<uint32_t>(AnfAlgo::GetNodeAttr<int64_t>(kernel_node, kAttrIndex));
    MS_LOG(INFO) << "Weight full name as PS key " << weight_full_name_ << ", key count is " << index_;

    input_size_list_.push_back(sizeof(size_t));
    auto weight_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 1);
    size_t weight_size_ = std::accumulate(weight_shape.begin(), weight_shape.end(), sizeof(T), std::plus<T>());
    input_size_list_.push_back(weight_size_);
    output_size_list_.push_back(0);

    server_num_ = ps::PSContext::instance()->server_num();
    return;
  }

  void InitKernel(const CNodePtr &kernel_node) { return; }

 protected:
  void InitSizeLists() { return; }

 private:
  uint32_t index_;
  std::string weight_full_name_;
  uint32_t server_num_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_PS_PULL_KERNEL_H_
