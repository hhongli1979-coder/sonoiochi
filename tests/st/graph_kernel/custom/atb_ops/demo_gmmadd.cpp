/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

// #include "mindspore/ccsrc/pipeline/pynative/grad/function.h"
// #include "kernel/ascend/pyboost/customize/custom_aclnn_launch.h"
// #include "pybind11/pybind11.h"
// #include "ir/tensor.h"
// #include "mindspore/ops/kernel/common/pyboost/pyboost_utils.h"
// #include <acl/acl.h>
// #include <atb/atb_infer.h>
// #include "runtime/pynative/op_runner.h"
// #include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
// #include "mindspore/ops/kernel/common/pyboost/op_runner.h"
// #include "ir/dtype/type_id.h"
#include "ms_extension.h"
#include "atb_common.h"
#include <acl/acl.h>
#include <atb/atb_infer.h>

using Tensor = mindspore::tensor::Tensor;
using TensorPtr = mindspore::tensor::TensorPtr;
using BaseTensor = mindspore::tensor::BaseTensor;
using BaseTensorPtr = mindspore::tensor::BaseTensorPtr;
using BaseTensorPtrList = mindspore::tensor::BaseTensorPtrList;

class CustomAtbOp : public mindspore::kernel::pyboost::OpRunner {
 public:
  using OpRunner::OpRunner;
  ~CustomAtbOp() = default;
};

atb::Tensor AtbTensor(const BaseTensorPtr &t) {
  static std::map<mindspore::TypeId, aclDataType> dtypeMap = {
    {mindspore::kNumberTypeBool, ACL_BOOL},     {mindspore::kNumberTypeFloat16, ACL_FLOAT16},
    {mindspore::kNumberTypeFloat32, ACL_FLOAT}, {mindspore::kNumberTypeInt32, ACL_INT32},
    {mindspore::kNumberTypeInt64, ACL_INT64},   {mindspore::kNumberTypeBFloat16, ACL_BF16},
  };
  atb::Tensor a;
  a.desc.dtype = dtypeMap[t->data_type()];
  a.desc.format = ACL_FORMAT_ND;
  auto shape = t->shape();
  a.desc.shape.dimNum = shape.size();
  for (size_t i = 0; i < shape.size(); i++) {
    a.desc.shape.dims[i] = shape[i];
  }
  a.dataSize = atb::Utils::GetTensorSize(a);
  MS_EXCEPTION_IF_NULL(t->device_address());
  MS_EXCEPTION_IF_NULL(t->device_address()->GetMutablePtr());
  a.deviceData = t->device_address()->GetMutablePtr();
  return a;
}

using PyBoostUtils = mindspore::kernel::pyboost::PyBoostUtils;

BaseTensorPtr gmmadd(const BaseTensorPtr &x, const BaseTensorPtr &w, const BaseTensorPtr &num,
                     const BaseTensorPtr &out) {
  // MS_LOG(WARNING) << "CDS DEBUG begin gmmadd x addr: " << x->device_address()->GetMutablePtr();
  // MS_LOG(WARNING) << "CDS DEBUG begin gmmadd w addr: " << w->device_address()->GetMutablePtr();
  // MS_LOG(WARNING) << "CDS DEBUG begin gmmadd num addr: " << num->device_address()->GetMutablePtr();
  // MS_LOG(WARNING) << "CDS DEBUG begin gmmadd out addr: " << out->device_address()->GetMutablePtr();
  auto p = std::make_shared<mindspore::Primitive>("CustomAtb");
  auto oprunner = std::make_shared<CustomAtbOp>(p, mindspore::runtime::OpRunner::GetDeviceContext("Ascend"));
  oprunner->set_stream_id(PyBoostUtils::cur_stream_id());
  // BaseTensorPtrList inputs = {x, w, num, out};
  BaseTensorPtrList inputs = {x, w, num};
  BaseTensorPtrList outputs = {out};
  PyBoostUtils::PrepareOpInputs(oprunner->device_context(), oprunner->stream_id(), inputs);
  // out->set_need_pipeline_sync(true);
  // oprunner->set_outputs(outputs);
  PyBoostUtils::PrepareOpOutputs(oprunner->device_context(), oprunner->stream_id(), outputs);

  PyBoostUtils::DispatchRun(std::make_shared<mindspore::runtime::PyBoostDeviceTask>([oprunner, inputs, out]() {
    PyBoostUtils::MallocOpInputs(oprunner->device_context(), inputs);
    PyBoostUtils::MallocOpOutputs(oprunner->device_context(), {out});

    atb::infer::GroupedMatmulInplaceAddParam param;
    param.transposeA = false;
    param.transposeB = false;
    atb::Operation *op = nullptr;
    atb::Status st = atb::CreateOperation(param, &op);
    // MS_LOG(WARNING) << "CDS DEBUG 1 st="<<st;

    atb::VariantPack variantPack;
    for (auto &inp : inputs) {
      variantPack.inTensors.push_back(AtbTensor(inp));
    }
    variantPack.inTensors.push_back(AtbTensor(out));
    variantPack.outTensors = {variantPack.inTensors[3]};
    // for (auto &output : outputs) {
    // variantPack.outTensors.push_back(AtbTensor(output));
    //}

    atb::Context *context = nullptr;
    st = atb::CreateContext(&context);
    // MS_LOG(WARNING) << "CDS DEBUG 2 st="<<st;
    aclrtStream stream = nullptr;
    // auto status = aclrtCreateStream(&stream);
    stream =
      static_cast<aclrtStream>(oprunner->device_context()->device_res_manager_->GetStream(oprunner->stream_id()));
    context->SetExecuteStream(stream);

    uint64_t workspaceSize = 0;
    st = op->Setup(variantPack, workspaceSize, context);
    // MS_LOG(WARNING) << "CDS DEBUG 3 st="<<st << "  workspaceSize="<<workspaceSize;
    void *workspace = nullptr;
    if (workspaceSize > 0) {
      st = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
      // MS_LOG(WARNING) << "CDS DEBUG 31 st="<<st << "  workspace="<<workspace;
    }

    st = op->Execute(variantPack, (uint8_t *)workspace, workspaceSize, context);
    // MS_LOG(WARNING) << "CDS DEBUG 4 st="<<st;
    if (workspace != nullptr) {
      st = aclrtFree(workspace);
      // MS_LOG(WARNING) << "CDS DEBUG 41 st="<<st;
      workspace = nullptr;
    }
    // (void)aclrtDestroyStream(stream);
    st = atb::DestroyOperation(op);
    // MS_LOG(WARNING) << "CDS DEBUG 5 st="<<st;
    st = atb::DestroyContext(context);
    // MS_LOG(WARNING) << "CDS DEBUG 6 st="<<st;
  }));

  // MS_LOG(WARNING) << "CDS DEBUG end gmmadd out addr: " << out->device_address()->GetMutablePtr();
  return out;
}

PYBIND11_MODULE(MS_EXTENSION_NAME, m) { m.def("gmmadd", &gmmadd, "GroupedMatMulAdd"); }
