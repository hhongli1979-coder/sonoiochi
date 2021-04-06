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

#ifndef MINDSPORE_CCSRC_PS_SERVER_KERNEL_UPDATE_MODEL_KERNEL_H_
#define MINDSPORE_CCSRC_PS_SERVER_KERNEL_UPDATE_MODEL_KERNEL_H_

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
class UpdateModelKernel : public RoundKernel {
 public:
  UpdateModelKernel() = default;
  ~UpdateModelKernel() override = default;

  void Init(size_t threshold) override;
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs);
  bool Reset() override;
  void OnLastCnt(std::shared_ptr<core::MessageHandler> msg) override;
  void Barrier() override;

 private:
  TrainEngine *train_engine_;
  FuncGraphPtr func_graph_;

  bool JudgeUpdateModelCntIsEnough(std::shared_ptr<FBBuilder> fbb);
  bool UpdateModel(const schema::RequestUpdateModel *update_model_req, std::shared_ptr<FBBuilder> fbb);
  std::map<std::string, PushInputs> ParseFeatureMap(const schema::RequestUpdateModel *update_model_req);
  bool ReportUpdateModelCnt(std::shared_ptr<FBBuilder> fbb, const schema::RequestUpdateModel *update_model_req);
  void BuildUpdateModelRsp(std::shared_ptr<FBBuilder> fbb, const schema::ResponseCode retcode,
                           const std::string &reason, const std::string &next_req_time);
};
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_SERVER_KERNEL_UPDATE_MODEL_KERNEL_H_
