/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_LITE_SRC_EXTENDRT_DELEGATE_ASCEND_GE_DELEGATE_H_
#define MINDSPORE_LITE_SRC_EXTENDRT_DELEGATE_ASCEND_GE_DELEGATE_H_

#include <memory>
#include <vector>
#include <string>
#include "extendrt/delegate/type.h"
#include "src/extendrt/utils/func_graph_utils.h"
#include "extendrt/delegate/ascend_native/ascend_native_base_kernel.h"
#include "extendrt/delegate/ascend_native/sub_graph_helper.h"
#include "extendrt/delegate/ascend_native/delegate_allocator.h"
#include "include/api/context.h"
#include "src/common/config_infos.h"

namespace mindspore {
class AscendGEDelegate : public ExtendDelegate {
 public:
  AscendGEDelegate(const std::shared_ptr<Context> &ctx, const ConfigInfos &config_infos)
      : ctx_(ctx), config_infos_(config_infos) {}
  ~AscendGEDelegate() override = default;

  void ReplaceNodes(const std::shared_ptr<FuncGraph> &graph) override;

  bool IsDelegateNode(const std::shared_ptr<AnfNode> &node) override;

  std::shared_ptr<kernel::BaseKernel> CreateKernel(const std::shared_ptr<AnfNode> &node) override;

 private:
  std::shared_ptr<Context> ctx_{nullptr};
  ConfigInfos config_infos_;
};
}  // namespace mindspore

#endif  // MINDSPORE_LITE_SRC_EXTENDRT_DELEGATE_ASCEND_GE_DELEGATE_H_
