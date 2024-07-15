/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_OPAPI_CUSTOM_ACLNN_KERNEL_FACTORY_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_OPAPI_CUSTOM_ACLNN_KERNEL_FACTORY_H_
#include <vector>
#include <string>
#include <utility>
#include <memory>
#include "ops/base_operator.h"
#include "transform/acl_ir/acl_convert.h"
#include "plugin/device/ascend/kernel/opapi/aclnn/custom_aclnn_kernel.h"
#include "plugin/device/ascend/kernel/opapi/aclnn/pyboost_custom_aclnn_kernel.h"
namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kTensorNum1 = 1;
constexpr size_t kTensorNum2 = 2;
constexpr size_t kTensorNum3 = 3;
constexpr size_t kTensorNum4 = 4;
constexpr size_t kTensorNum5 = 5;
constexpr size_t kTensorNum6 = 6;
constexpr size_t kTensorNum7 = 7;
constexpr size_t kTensorNum8 = 8;
constexpr size_t kTensorNum9 = 9;
constexpr size_t kTensorNum10 = 10;
constexpr size_t kTensorNum11 = 11;
constexpr size_t kTensorNum12 = 12;

template <size_t arg_num>
std::shared_ptr<AclnnKernelMod> CreateCustomAclnnKernelModInstance(const std::string &op_type) {
  return std::make_shared<CustomAclnnKernelMod<arg_num>>(op_type);
}

template <size_t arg_num>
std::shared_ptr<AclnnKernelMod> CreatePyboostCustomAclnnKernelModInstance(const std::string &op_type) {
  return std::make_shared<PyboostCustomAclnnKernelMod<arg_num>>(op_type);
}

std::map<size_t, std::function<std::shared_ptr<AclnnKernelMod>(const std::string &)>> custom_aclnn_creators = {
  {kTensorNum1, &CreateCustomAclnnKernelModInstance<kTensorNum1>},
  {kTensorNum2, &CreateCustomAclnnKernelModInstance<kTensorNum2>},
  {kTensorNum3, &CreateCustomAclnnKernelModInstance<kTensorNum3>},
  {kTensorNum4, &CreateCustomAclnnKernelModInstance<kTensorNum4>},
  {kTensorNum5, &CreateCustomAclnnKernelModInstance<kTensorNum5>},
  {kTensorNum6, &CreateCustomAclnnKernelModInstance<kTensorNum6>},
  {kTensorNum7, &CreateCustomAclnnKernelModInstance<kTensorNum7>},
  {kTensorNum8, &CreateCustomAclnnKernelModInstance<kTensorNum8>},
  {kTensorNum9, &CreateCustomAclnnKernelModInstance<kTensorNum9>},
  {kTensorNum10, &CreateCustomAclnnKernelModInstance<kTensorNum10>},
  {kTensorNum11, &CreateCustomAclnnKernelModInstance<kTensorNum11>},
  {kTensorNum12, &CreateCustomAclnnKernelModInstance<kTensorNum12>}};

std::map<size_t, std::function<std::shared_ptr<AclnnKernelMod>(const std::string &)>> pyboost_custom_aclnn_creators = {
  {kTensorNum1, &CreatePyboostCustomAclnnKernelModInstance<kTensorNum1>},
  {kTensorNum2, &CreatePyboostCustomAclnnKernelModInstance<kTensorNum2>},
  {kTensorNum3, &CreatePyboostCustomAclnnKernelModInstance<kTensorNum3>},
  {kTensorNum4, &CreatePyboostCustomAclnnKernelModInstance<kTensorNum4>},
  {kTensorNum5, &CreatePyboostCustomAclnnKernelModInstance<kTensorNum5>},
  {kTensorNum6, &CreatePyboostCustomAclnnKernelModInstance<kTensorNum6>},
  {kTensorNum7, &CreatePyboostCustomAclnnKernelModInstance<kTensorNum7>},
  {kTensorNum8, &CreatePyboostCustomAclnnKernelModInstance<kTensorNum8>},
  {kTensorNum9, &CreatePyboostCustomAclnnKernelModInstance<kTensorNum9>},
  {kTensorNum10, &CreatePyboostCustomAclnnKernelModInstance<kTensorNum10>},
  {kTensorNum11, &CreatePyboostCustomAclnnKernelModInstance<kTensorNum11>},
  {kTensorNum12, &CreatePyboostCustomAclnnKernelModInstance<kTensorNum12>}};

}  // namespace

std::shared_ptr<AclnnKernelMod> GetCustomAclnnKernelMod(std::string op_type, size_t arg_num) {
  auto it = custom_aclnn_creators.find(arg_num);
  if (it != custom_aclnn_creators.end()) {
    return it->second(op_type);
  } else {
    MS_LOG(ERROR) << "Aclnn custom only support arg nums between 1 and 12, but get: " << arg_num;
    return nullptr;
  }
}

std::shared_ptr<AclnnKernelMod> GetCustomAclnnKernelMod(const AnfNodePtr &anf_node) {
  auto primitive = GetCNodePrimitive(anf_node);
  auto op_type = GetValue<std::string>(primitive->GetAttr("reg_op_name"));
  auto arg_num = AnfUtils::GetInputTensorNum(anf_node) + AnfUtils::GetOutputTensorNum(anf_node);
  MS_LOG(INFO) << "Kernel " << anf_node->fullname_with_scope() << " is a custom op, op type : " << op_type
               << ", arg num : " << arg_num;
  GetCustomAclnnKernelMod(op_type, arg_num);
}

std::shared_ptr<AclnnKernelMod> GetPyboostCustomAclNNKernelMod(std::string op_type, size_t arg_num) {
  auto it = pyboost_custom_aclnn_creators.find(arg_num);
  if (it != pyboost_custom_aclnn_creators.end()) {
    return it->second(op_type);
  } else {
    MS_LOG(ERROR) << "Aclnn custom only support arg nums between 1 and 12, but get: " << arg_num;
    return nullptr;
  }
}

}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_OPAPI_CUSTOM_ACLNN_KERNEL_FACTORY_H_
