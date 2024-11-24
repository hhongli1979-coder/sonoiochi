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

#include "mindspore/ops/kernel/ascend/pyboost/customize/silent_check_v3.h"
#include <cassert>
#include <cstdint>
#include <functional>
#include <memory>
#include <tuple>
#include <unordered_map>
#include <vector>
#include "ir/scalar.h"
#include "kernel/kernel.h"
#include "mindapi/base/shape_vector.h"
#include "mindapi/base/type_id.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "kernel/common/pyboost/pyboost_utils.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"
#include "mindapi/base/types.h"
#include "runtime/hardware/device_context.h"
#include "runtime/hardware/device_context_manager.h"
#include "transform/acl_ir/op_api_convert.h"
#include "transform/acl_ir/op_api_exec.h"
#include "utils/log_adapter.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace silentcheck {
using BaseTensor = tensor::BaseTensor;
using BaseTensorPtr = tensor::BaseTensorPtr;
using KernelTensor = kernel::KernelTensor;
using transform::_aclCreateTensor;
using transform::aclOpExecutor;
using transform::aclTensor;
using transform::GetOpApiFunc;

namespace {
constexpr char kNpuAsdEnable[] = "NPU_ASD_ENABLE";
constexpr char kNameSilentCheckV2[] = "SilentCheckV2";

std::string ltrim(const std::string &str) { return std::regex_replace(str, std::regex("^\\s+"), std::string("")); }

std::string rtrim(const std::string &str) { return std::regex_replace(str, std::regex("\\s+$"), std::string("")); }

std::string trim(const std::string &str) { return ltrim(rtrim(str)); }

std::vector<std::string> split(const std::string &str, char delim) {
  std::vector<std::string> result;
  std::stringstream ss(str);
  std::string item;

  while (getline(ss, item, delim)) {
    result.emplace_back(item);
  }

  return result;
}

// parse string in format "value0,value1" satisfying value0 > value1 to two int values and then convert them to float
std::vector<float> parse_thresh(const std::string &value, float min_val) {
  constexpr size_t kNumAsdThreshItems = 2;
  std::vector<float> values;
  auto items = split(value, ',');
  if (items.size() != kNumAsdThreshItems) {
    return values;
  }
  try {
    for (const auto &elem : items) {
      float val = std::stoll(trim(elem));
      if (val < min_val) {
        val = min_val;
      }
      values.push_back(val);
    }
  } catch (std::logic_error const &ex) {
    return {};
  }
  if (values.front() <= values.back()) {
    return {};
  }
  return values;
}

std::vector<float> parse_thresh(const std::string &env_var, const std::string &default_val, float min_val) {
  auto env_value = common::GetEnv(env_var);
  auto values = parse_thresh(env_value, min_val);
  if (!values.empty()) {
    return values;
  }

  if (!env_value.empty()) {
    MS_LOG(WARNING) << "Value of environment var " << env_var << " is invalid, use default value " << default_val
                    << " instead.";
  }

  values = parse_thresh(default_val, min_val);
  if (values.empty()) {
    MS_LOG(EXCEPTION) << "Default value of environment var " << env_var << " is invalid, of which value is "
                      << default_val;
  }
  return values;
}

int GetNpuAsdDetectValue() {
  auto var_val = common::GetEnv(kNpuAsdEnable);
  if (var_val.empty()) {
    return 0;
  }

  if (var_val.size() != 1 || var_val[0] < '0' || var_val[0] > '3') {
    MS_LOG(WARNING) << "Valid values of " << kNpuAsdEnable << " are 0, 1, 2 and 3, but got " << var_val << ".";
    return 0;
  }

  return var_val[0] - '0';
}

bool IsNpuAsdEnable() {
  auto ctx = MsContext::GetInstance();
  auto device_target = ctx->get_param<std::string>(MS_CTX_DEVICE_TARGET);
  if (device_target != kAscendDevice) {
    return false;
  }
  if (ctx->ascend_soc_version() == kAscendVersion910) {
    return false;
  }
  static int npu_asd_enable = GetNpuAsdDetectValue();
  return npu_asd_enable > 0;
}
}  // namespace

SilentChecker::SilentChecker(const DeviceContext *device_context) : device_context_(device_context) {
  if (device_context_ == nullptr) {
    device_context_ = mindspore::device::DeviceContextManager::GetInstance().GetDeviceContext(kAscendDevice).get();
  }
  MS_EXCEPTION_IF_NULL(device_context_->device_res_manager_);

  // create kernel modules
  kernel_norm_ = device_context_->GetKernelExecutor(false)->CreateKernelMod(ops::kNameNorm);
  MS_EXCEPTION_IF_NULL(kernel_norm_);
  kernel_silent_check_ = device_context_->GetKernelExecutor(false)->CreateKernelMod(ops::kNameSilentCheckV2);
  MS_EXCEPTION_IF_NULL(kernel_silent_check_);

  // create constants used by aclnnNorm
  p_scalar_ = std::make_shared<KernelTensor>(nullptr, kTypeNone, kNone);
  dim_ = std::make_shared<KernelTensor>(std::make_shared<abstract::TensorShape>(std::vector<int64_t>{}), kInt64,
                                        MakeValue(std::vector<int64_t>{}));
  // p_scalar_ = GenerateKernelTensor(kNumberTypeFloat32, ShapeVector{}, MakeValue<float>(2.0));
  keep_dim_ = std::make_shared<KernelTensor>(nullptr, kBool, MakeValue(false));

  // create constants used by aclnnSilentCheck
  auto upper_thresh = parse_thresh("NPU_ASD_UPPER_THRESH", "1000000,10000", 3);
  auto sigma_thresh = parse_thresh("NPU_ASD_SIGMA_THRESH", "100000,5000", 3);
  c_min_steps_ = std::make_shared<KernelTensor>(nullptr, kInt64, MakeValue<int64_t>(100));
  c_thresh_l1_ = std::make_shared<KernelTensor>(nullptr, kFloat32, MakeValue<float>(upper_thresh.front()));
  c_coeff_l1_ = std::make_shared<KernelTensor>(nullptr, kFloat32, MakeValue<float>(sigma_thresh.front()));
  c_thresh_l2_ = std::make_shared<KernelTensor>(nullptr, kFloat32, MakeValue<float>(upper_thresh.back()));
  c_coeff_l2_ = std::make_shared<KernelTensor>(nullptr, kFloat32, MakeValue<float>(sigma_thresh.back()));
  npu_asd_detect_ = std::make_shared<KernelTensor>(nullptr, kInt64, MakeValue<int64_t>(GetNpuAsdDetectValue()));
}

SilentChecker &SilentChecker::GetInstance() {
  static std::unique_ptr<SilentChecker> inst_ptr = nullptr;
  if (inst_ptr == nullptr) {
    // TODO(fanrui) set device_context
    inst_ptr.reset(new SilentChecker(nullptr));
    MS_EXCEPTION_IF_NULL(inst_ptr);
  }
  return *inst_ptr;
}

SilentChecker::~SilentChecker() {
  // TODO(fanrui)
  // do nothing
}

void SilentChecker::RegisterCheck(const kernel::KernelModPtr &kernel_mod) {
  check_states_[kernel_mod.get()] = std::make_shared<CheckState>();
}

void SilentChecker::InitializeCheck(const kernel::KernelModPtr &kernel_mod, const kernel::KernelTensor *dout) {
  auto iter = check_states_.find(kernel_mod.get());
  if (iter == check_states_.end()) {
    MS_LOG(EXCEPTION) << "Not find check state for kenrel mod with name " << kernel_mod->primitive()->name();
  }
  auto &state = iter->second;
  state->val = GenerateKernelTensor(dout->dtype_id(), ShapeVector{});
  state->sfda = GenerateKernelTensor(kNumberTypeFloat32, ShapeVector{3});
  state->step = GenerateKernelTensor(kNumberTypeInt64, ShapeVector{1});
  state->result = GenerateKernelTensor(kNumberTypeInt32, ShapeVector{1});
}

void SilentChecker::ExecuteCheck(const kernel::KernelMod *kernel_mod, const kernel::KernelTensor *dout,
                                 void *stream_ptr) {
  if (!IsNpuAsdEnable()) {
    return;
  }

  MS_EXCEPTION_IF_NULL(dout);
  MS_EXCEPTION_IF_NULL(stream_ptr);

  auto iter = check_states_.find(kernel_mod);
  if (iter == check_states_.end()) {
    MS_LOG(WARNING) << "Not found check state for kenrel mod with name " << kernel_mod->primitive()->name()
                    << ", ignore it.";
    return;
  }
  auto &state = iter->second;
  LaunchNormAsync(dout, state, stream_ptr);
  LaunchSilentCheckAsync(dout, state, stream_ptr);
}

void SilentChecker::LaunchNormAsync(const KernelTensor *dout, const CheckStatePtr &state, void *stream_ptr) {
  vector<KernelTensor *> inputs{const_cast<KernelTensor *>(dout), p_scalar_.get(), dim_.get(), keep_dim_.get()};
  vector<KernelTensor *> outputs{state->val.get()};
  vector<KernelTensor *> workspace;

  auto ret = kernel_norm_->Resize(inputs, outputs);
  if (ret) {
    MS_LOG(EXCEPTION) << "Call Resize error, error id is " << ret;
  }
  auto work_space = kernel_norm_->GetWorkspaceSizeList();
  if (!work_space.empty() && work_space[0] != 0) {
    state->worspace_addr =
      runtime::DeviceAddressUtils::CreateWorkspaceAddress(device_context_, kDefaultStreamIndex, work_space[0]);
    workspace.emplace_back(state->worspace_addr->kernel_tensor().get());
  }

  if (!kernel_norm_->Launch(inputs, workspace, outputs, stream_ptr)) {
    MS_LOG(EXCEPTION) << "Device do silent check, launch " << kernel_norm_->primitive()->name() << " failed.";
  }
}

void SilentChecker::LaunchSilentCheckAsync(const KernelTensor *dout, const CheckStatePtr &state, void *stream_ptr) {
  vector<KernelTensor *> inputs{state->val.get(),   const_cast<KernelTensor *>(dout),
                                state->sfda.get(),  state->step.get(),
                                c_min_steps_.get(), c_thresh_l1_.get(),
                                c_coeff_l1_.get(),  c_thresh_l2_.get(),
                                c_thresh_l2_.get(), npu_asd_detect_.get()};
  vector<KernelTensor *> outputs{const_cast<KernelTensor *>(dout), state->sfda.get(), state->step.get(),
                                 state->result.get()};
  vector<KernelTensor *> workspace;

  auto ret = kernel_silent_check_->Resize(inputs, outputs);
  if (ret) {
    MS_LOG(EXCEPTION) << "Call Resize error, error id is " << ret;
  }
  auto work_space = kernel_silent_check_->GetWorkspaceSizeList();
  if (!work_space.empty() && work_space[0] != 0) {
    auto addr =
      runtime::DeviceAddressUtils::CreateWorkspaceAddress(device_context_, kDefaultStreamIndex, work_space[0]);
    workspace.emplace_back(addr->kernel_tensor().get());
  }

  if (!kernel_silent_check_->Launch(inputs, workspace, outputs, stream_ptr)) {
    MS_LOG(EXCEPTION) << "Device do silent check, launch " << kernel_silent_check_->primitive()->name() << " failed.";
  }
}

KernelTensorPtr SilentChecker::GenerateKernelTensor(TypeId dtype_id, const ShapeVector &shape, const ValuePtr &value) {
  ShapeVector shape_vec = {};
  int64_t num_elems = 1;
  for (const auto &dim : shape) {
    num_elems *= dim;
  }
  auto mem_size = UnitSizeInBytes(dtype_id) * num_elems;
  auto addr = device_context_->device_res_manager_->AllocateMemory(mem_size, kDefaultStreamIndex);
  MS_EXCEPTION_IF_NULL(addr);
  auto tensor = std::make_shared<kernel::KernelTensor>(addr, mem_size, Format::DEFAULT_FORMAT, dtype_id, shape,
                                                       device_context_->device_context_key().device_name_,
                                                       device_context_->device_context_key().device_id_);
  tensor->set_stream_id(kDefaultStreamIndex);
  tensor->SetType(std::make_shared<TensorType>(TypeIdToType(dtype_id)));
  tensor->SetShape(std::make_shared<abstract::TensorShape>(shape));
  if (value) {
    tensor->SetValue(value);
  }
  return tensor;
}
}  // namespace silentcheck
}  // namespace mindspore
