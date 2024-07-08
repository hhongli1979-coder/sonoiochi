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
#include "include/common/pybind_api/api_register.h"
#include "pipeline/pynative/pynative_execute.h"
#include "pipeline/pynative/forward/forward.h"
#include "pipeline/pynative/pynative_utils.h"
#include "pipeline/pynative/op_function/converter.h"
#include "pipeline/jit/ps/parse/data_converter.h"
#include "pybind_api/gil_scoped_long_running.h"
#include "pipeline/pynative/predict_out_type_map.h"
#include "pipeline/pynative/forward/forward_task.h"
#include "mindspore/core/ops/auto_generate/gen_ops_def.h"
#include "kernel/pyboost/auto_generate/inner_comm_isend.h"

namespace mindspore::pynative {
/*
py::object Pyboost_InnerCommIsend_Base(const PrimitivePtr &prim, const py::list &args) {
MS_LOG(DEBUG) << "Run Pyboost_InnerCommIsend start";
auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
op_run_info->signatures = ops::gInnerCommIsend.signatures_;
static Converter converter(&ops::gInnerCommIsend);
converter.Parse(args);
auto tensor = converter.ToTensor(args, kIndex0);
auto dst = converter.ToInt(args, kIndex1);
auto group = converter.ToString(args, kIndex2);
auto tag = converter.ToInt(args, kIndex3);

static auto top_type = PredictOutType(op_run_info);
auto node = stub::MakeTopNode(top_type);
auto handle = std::make_shared<CommHandlePy>();
GilReleaseWithCheck release_gil;
op_run_info->stub_output = node.second;
op_run_info->source_type = converter.source_type();
DispatchOp(std::make_shared<FrontendTask>(
  [tensor, dst, group, tag, handle](const FrontendOpRunInfoPtr &op_run_info) {
    MS_LOG(DEBUG) << "Run frontend task Pyboost_InnerCommIsend start";
    auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
    kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

    // stub tensor to tensor.
    auto tensor_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(tensor, true, op_run_info->requires_grad);

    // Create op
    auto op = CREATE_PYBOOST_OP(InnerCommIsend, op_run_info->base_op_run_info.device_target);

    // Do mixed precision and implicit cast
    static const std::vector<std::vector<size_t>> same_type_table{};
    auto [cast_tensor_tensor, cast_dst, cast_group, cast_tag] =
      PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, tensor_tensor, dst, group, tag);

    // Run op
    (void)op->Call(cast_tensor_tensor, cast_dst, cast_group, cast_tag, handle);

    // Data sync in mix mode(Graph and PyNative)
    PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_tensor_tensor, cast_dst, cast_group, cast_tag});

    // Update op and op_run_info by op outputs
    PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

    // Do auto grad
    if (op_run_info->requires_grad) {
      PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_tensor_tensor, cast_dst, cast_group, cast_tag});
    }
    kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

    MS_LOG(DEBUG) << "Run frontend task Pyboost_InnerCommIsend end";
  },
  op_run_info));
MS_LOG(DEBUG) << "Run Pyboost_InnerCommIsend end";
auto handle_py = py::cast(handle);
return py::make_tuple(node.first, handle_py);
}

py::object Pyboost_InnerCommIsend(const py::args &args) {
if (args.size() != kIndex2) {
  MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                    << ", but got " << args.size();
}
const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp, prim->name(),
                                   false, true);
return Pyboost_InnerCommIsend_Base(prim, args[1]);
}

class InnerCommIsendPrimAdapter : public PrimitiveFunctionAdapter {
public:
InnerCommIsendPrimAdapter() : PrimitiveFunctionAdapter() {}
~InnerCommIsendPrimAdapter() = default;
std::string name() override { return "InnerCommIsend"; }
py::object Call(const py::args &args) {
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     "InnerCommIsend", false, true);
  return Pyboost_InnerCommIsend_Base(prim::kPrimInnerCommIsend, args);
}
};
void RegisterPyBoostFunction(py::module *m) {
(void)py::class_<InnerCommIsendPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<InnerCommIsendPrimAdapter>>(
  *m, "InnerCommIsendPrim_")
  .def(py::init<>())
  .def("__call__", &InnerCommIsendPrimAdapter::Call, "Call InnerCommIsend op.");
}*/
}  // namespace mindspore::pynative
