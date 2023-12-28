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

#include "plugin/device/ascend/kernel/pyboost/customize/fill.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "kernel/pyboost/op_register.h"
#include "kernel/pyboost/py_boost_utils.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::TensorPtr FillAscendCustomize(const std::shared_ptr<OpRunner> &op, const ValueTuplePtr &shape,
                                      const ScalarPtr &value, const TypePtr &dtype) {
 MS_LOG(DEBUG) << "Call start";
 MS_EXCEPTION_IF_NULL(shape);
 MS_EXCEPTION_IF_NULL(dtype);

 auto shape_value = shape->value();
 auto ndim = shape_value.size();
 std::vector<int64_t> shape_vect(ndim);
 for (size_t i = 0; i < ndim; ++i) {
   shape_vect[i] = GetValue<int64_t>(shape_value[i]);
 }

 auto output = std::make_shared<tensor::Tensor>(dtype->type_id(), shape_vect);
 output->set_lazy_callback([]() { runtime::OpExecutor::GetInstance().WaitAll(); });
 op->SetOutput({output});
 op->SetOutputAbs(output->ToAbstract());
 PrepareOpOutputs(op->device_context(), op->outputs());

 // Async
 DispatchRun(std::make_shared<pynative::PyBoostDeviceTask>([op, value]() {
   auto device_context = op->device_context();
   const auto &outputs = op->outputs();
   // Malloc for output tensors
   MallocOpOutputs(device_context, outputs);
   auto stream_ptr = device_context->device_res_manager_->GetStream(kDefaultStreamIndex);
   LAUNCH_ACLNN(aclnnInplaceFillScalar, device_context, stream_ptr, outputs[0], value);
 }));

 return output;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
