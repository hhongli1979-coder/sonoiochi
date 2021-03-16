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

#ifndef MINDSPORE_EXCHANGE_KEYS_KERNEL_H
#define MINDSPORE_EXCHANGE_KEYS_KERNEL_H

#include <vector>
#include "ps/common/common.h"
#include "ps/server/kernel/round/round_kernel.h"
#include "ps/server/kernel/round/round_kernel_factory.h"
#include "ps/server/device_meta.h"
#include "mindarmour/cipher/cipher_mgr.h"

namespace mindspore {
namespace ps {
class ExchangeKeysKernel : public RoundKernel {
 public:
  ExchangeKeysKernel() = default;
  ~ExchangeKeysKernel() override = default;
  void Init(size_t required_cnt) override { cipher_mgr = &mindarmour::CipherMgr::GetInstance(); }
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;
  bool Reset() override;

 private:
  mindarmour::CipherMgr *cipher_mgr;
};
}  // namespace ps
}  // namespace mindspore

#endif  // MINDSPORE_EXCHANGE_KEYS_KERNEL_H
