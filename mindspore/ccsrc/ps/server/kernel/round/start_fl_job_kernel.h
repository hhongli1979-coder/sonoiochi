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

#ifndef MINDSPORE_CCSRC_PS_SERVER_KERNEL_START_FL_JOB_KERNEL_H_
#define MINDSPORE_CCSRC_PS_SERVER_KERNEL_START_FL_JOB_KERNEL_H_

#include <map>
#include <memory>
#include <string>
#include <vector>
#include "ps/common/common.h"
#include "ps/server/kernel/round/round_kernel.h"
#include "ps/server/kernel/round/round_kernel_factory.h"
#include "mindarmour/cipher/cipher_mgr.h"
#include "ps/server/train_engine.h"

namespace mindspore {
namespace ps {
class StartFLJobKernel : public RoundKernel {
 public:
  StartFLJobKernel() = default;
  ~StartFLJobKernel() override = default;

  void Init(size_t required_cnt) override;
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;
  bool Reset() override;

 private:
  TrainEngine *train_engine_;
  FuncGraphPtr func_graph_;

  bool JudgeStartFLJobCntIsEnough(std::shared_ptr<FBBuilder> fbb);
  DeviceMeta CreateDeviceMeta(const schema::RequestFLJob *start_fl_job_req);
  bool JudgeFLJobCond(std::shared_ptr<FBBuilder> fbb, const DeviceMeta &device_meta);
  bool ReportStartFLJobCnt(std::shared_ptr<FBBuilder> fbb, const schema::RequestFLJob *start_fl_job_req);
  bool StartFLJob(std::shared_ptr<FBBuilder> fbb, const DeviceMeta &device_meta);
  void BuildStartFLJobRsp(std::shared_ptr<FBBuilder> fbb, const schema::ResponseCode retcode, const std::string &reason,
                          const bool is_selected, const std::string &next_req_time,
                          std::map<std::string, AddressPtr> feature_maps = {});
  mindarmour::CipherMgr *cipher_mgr;
};
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_SERVER_KERNEL_START_FL_JOB_KERNEL_H_
