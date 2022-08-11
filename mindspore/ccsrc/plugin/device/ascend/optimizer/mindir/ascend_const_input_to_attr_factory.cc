/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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
#include "plugin/device/ascend/optimizer/mindir/ascend_const_input_to_attr_factory.h"

#include <memory>
#include "kernel/oplib/oplib.h"
#include "include/common/utils/utils.h"
#include "utils/log_adapter.h"

namespace mindspore::opt {

ConvertOpInfoRegister &ConvertOpInfoRegister::GetInstance() {
  static ConvertOpInfoRegister inst;
  return inst;
}

void ConvertOpInfoRegister::RegConvertOpInfo(ConvertOpInfo *reg_info) {
  MS_EXCEPTION_IF_NULL(reg_info);
  auto key = reg_info->GetOpName();
  auto find = op_info_map_.find(key);
  if (find != op_info_map_.end()) {
    MS_LOG(ERROR) << "This key (" << key << ")"
                  << " has been registered.";
    return;
  }
  MS_LOG(DEBUG) << "Reg Const input to attr info: " << key;
  op_info_map_[key] = reg_info;
}

ConvertOpInfo *ConvertOpInfoRegister::GetConvertOpInfo(const std::string &op_name) const {
  auto iter = op_info_map_.find(op_name);
  if (iter == op_info_map_.end()) {
    MS_LOG(DEBUG) << "Can't find const input to attr info for op " << op_name;
    return nullptr;
  }
  return iter->second;
}

ConvertOpInfoRegisterHelper::ConvertOpInfoRegisterHelper(const ConvertOpInfo &convert_op_info) {
  convert_op_info_ = std::make_shared<ConvertOpInfo>(convert_op_info);
  MS_EXCEPTION_IF_NULL(convert_op_info_);
  ConvertOpInfoRegister::GetInstance().RegConvertOpInfo(convert_op_info_.get());
}
}  // namespace mindspore::opt
