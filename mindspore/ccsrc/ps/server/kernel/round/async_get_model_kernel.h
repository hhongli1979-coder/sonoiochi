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

#ifndef MINDSPORE_CCSRC_PS_SERVER_KERNEL_ASYNC_GET_MODEL_KERNEL_H_
#define MINDSPORE_CCSRC_PS_SERVER_KERNEL_ASYNC_GET_MODEL_KERNEL_H_

#include <map>
#include <memory>
#include <string>
#include <vector>
#include "ps/common/common.h"
#include "ps/server/kernel/round/round_kernel.h"
#include "ps/server/kernel/round/round_kernel_factory.h"
#include "ps/server/train_engine.h"

namespace mindspore {
namespace ps {
class AsyncGetModelKernel : public RoundKernel {
 public:
  AsyncGetModelKernel() = default;
  ~AsyncGetModelKernel() override = default;

  void Init(size_t required_cnt) override;
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs);
  bool Reset() override { return true; }

 private:
  TrainEngine *train_engine_;

  bool GetModel(const schema::RequestGetModel *async_get_model_req, std::shared_ptr<FBBuilder> fbb);
  void BuildAsyncGetModelRsp(std::shared_ptr<FBBuilder> fbb, const schema::ResponseCode retcode,
                             const std::string &reason, const size_t iter,
                             const std::map<std::string, AddressPtr> &feature_maps);
};
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_SERVER_KERNEL_ASYNC_GET_MODEL_KERNEL_H_
