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

#ifndef MINDSPORE_CLIENT_LIST_KERNEL_H
#define MINDSPORE_CLIENT_LIST_KERNEL_H
#include <string>
#include <vector>
#include <memory>
#include "ps/common/common.h"
#include "ps/server/kernel/round/round_kernel.h"
#include "ps/server/kernel/round/round_kernel_factory.h"
#include "mindarmour/cipher/cipher_mgr.h"

namespace mindspore {
namespace ps {
class ClientListKernel : public RoundKernel {
 public:
  ClientListKernel() = default;
  ~ClientListKernel() override = default;
  void Init(size_t required_cnt) override {}
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;
  bool Reset() override;
  void BuildClientListRsp(std::shared_ptr<FBBuilder> client_list_resp_builder, const schema::ResponseCode retcode,
                          const string &reason, std::vector<std::string> clients, const string &next_req_time,
                          const int iteration);

 private:
  mindarmour::CipherMgr *cipher_mgr;
};
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CLIENT_LIST_KERNEL_H
