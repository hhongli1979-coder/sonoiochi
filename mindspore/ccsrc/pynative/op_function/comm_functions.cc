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
#include <string>
#include "utils/ms_utils.h"
#include "mindspore/ccsrc/pyboost/op_runner.h"
#include "runtime/pynative/op_runner.h"
#include "pynative/pynative_utils.h"
#include "pynative/op_function/comm_functions.h"
#include "mindspore/ccsrc/pyboost/op_register.h"
#include "mindspore/ccsrc/pyboost/functions/base.h"
#include "mindspore/ccsrc/pyboost/functions/auto_grad_guard.h"
#include "mindspore/ccsrc/pyboost/functions/base.h"
#include "mindspore/ccsrc/pyboost/auto_generate/dist_comm_all_reduce.h"
#include "include/common/utils/utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
inline const std::string &GetDeviceTarget() { return OpRunStatus::Get().device_target(); }
}
CommRetTuple dist_comm_allreduce(const BaseTensorPtr &input_tensor,
                                      const mindspore::StringImmPtr &op_type, const mindspore::StringImmPtr &group) {
    MS_LOG(DEBUG) << "In dist_comm_allreduce function";
    std::string device_target;
    const auto &group_str = GetValue<std::string>(group);
    if (group_str.compare(0, 4, "mccl") == 0) {
        device_target = "CPU";
    } else {
        device_target = GetDeviceTarget();
    }
    auto comm_handle_py = std::make_shared<hal::CommHandlePy>(mindspore::runtime::OpRunner::GetDeviceContext(device_target));
    comm_handle_py->comm_handle()->CreateEvent();
    auto comm_handle = comm_handle_py->comm_handle();

    auto op = CREATE_PYBOOST_OP(DistCommAllReduce, device_target);
    op->set_comm_handle(comm_handle);
    auto output = op->Call(input_tensor, op_type, group);
    auto ret = std::make_tuple<BaseTensorPtr, mindspore::hal::CommHandlePyPtr>(std::move(output), std::move(comm_handle_py));
    return ret;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
