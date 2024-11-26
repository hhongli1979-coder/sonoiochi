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

#include "${op_name}.h"

namespace mindspore::pynative {

${class_name}PrimAdapter::${class_name}PrimAdapter() : PrimitiveFunctionAdapter() {}

${class_name}PrimAdapter::~${class_name}PrimAdapter() = default;

std::string ${class_name}PrimAdapter::name() {
  return "${class_name}";
}

py::object ${class_name}PrimAdapter::Call(const py::list &args) {
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     "WeightQuantBatchMatmul", false, true);
  return Pyboost_WeightQuantBatchMatmul_Base(prim::kPrimWeightQuantBatchMatmul, args);
}

extern "C" DLL_EXPORT mindspore::pynative::${class_name}PrimAdapter* create_weight_quant_batch_matmul_adapter() {
  return new mindspore::pynative::${class_name}PrimAdapter();
}

}  // namespace mindspore::pynative
