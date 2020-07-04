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

#ifndef MINDSPORE_MINDSPORE_CCSRC_DEVICE_ASCEND_BACK_KERNEL_SELECTER_H
#define MINDSPORE_MINDSPORE_CCSRC_DEVICE_ASCEND_BACK_KERNEL_SELECTER_H
#include "device/ascend/kernel_select_ascend.h"
namespace mindspore {
namespace device {
namespace ascend {
class BackKernelSelecter : public KernelSelecter {
 public:
  BackKernelSelecter(const FuncGraphPtr &graph) : graph_(graph){};
  ~BackKernelSelecter() = default;

 protected:
  std::shared_ptr<kernel::KernelBuildInfo> ChooseMatchedKernelInfo(
    const CNodePtr &kernel_node,
    const std::vector<std::shared_ptr<kernel::KernelBuildInfo>> &kernel_info_list) override;

 private:
  FuncGraphPtr graph_;
  kernel::KernelBuildInfoPtr RefreshAgnosticKernelBuildInfo(const kernel::KernelBuildInfoPtr &kernel_build_info,
                                                            const std::vector<std::string> &format_list);
  std::shared_ptr<OutInfo> GetRealOutputNodeInfo(const CNodePtr &cnode);
  std::vector<std::string> InferedOutputFormat(const CNodePtr &cnode);
};

}  // namespace ascend
}  // namespace device
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_DEVICE_ASCEND_BACK_KERNEL_SELECTER_H
