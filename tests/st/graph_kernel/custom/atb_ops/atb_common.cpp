#include "atb_common.h"
#include <map>

#include "mindspore/ccsrc/pyboost/pyboost_utils.h"
#include "mindspore/ccsrc/pyboost/op_runner.h"
#include "mindspore/ccsrc/debug/profiler/profiler.h"
#include "runtime/pynative/op_runner.h"
#include "runtime/pynative/op_executor.h"
#include "mindspore/ccsrc/include/common/runtime_conf/runtime_conf.h"
#include "mindspore/ccsrc/runtime/pynative/task/device_task.h"
#include "mindspore/ccsrc/plugin/res_manager/ascend/stream_manager/ascend_stream_manager.h"

using PyBoostUtils = mindspore::kernel::pyboost::PyBoostUtils;
using DeviceContext = mindspore::device::DeviceContext;
using ProfilerRecorder = mindspore::runtime::ProfilerRecorder;

struct MemBlock {
  MemBlock(const DeviceContext *device_context, size_t size, uint32_t stream_id) {
    ptr_ = device_context->device_res_manager_->AllocateMemory(size, stream_id);
    if (ptr_ == nullptr) {
      MS_LOG(EXCEPTION) << "Alloc failed, size:" << size << ", stream_id:" << stream_id;
    }
    device_context_ = device_context;
  }
  ~MemBlock() { device_context_->device_res_manager_->FreeMemory(ptr_); }
  void *ptr_;
  const DeviceContext *device_context_;
};
using MemBlockPtr = std::shared_ptr<MemBlock>;

void *GetDataPtr(const BaseTensorPtr &t) {
  MS_EXCEPTION_IF_NULL(t->device_address());
  return t->device_address()->GetMutablePtr() + t->data().itemsize() * t->storage_offset();
}

bool CheckDataContiguous(const BaseTensorPtr &t) {
  if (t->is_contiguous()) {
    return true;
  }
  const auto &shape = t->shape();
  if (shape.empty()) {
    return {};
  }
  std::vector<int64_t> expect_strides(shape.size(), 1);
  int64_t strides = 1;
  for (size_t i = shape.size() - 1; i > 0; --i) {
    strides *= shape[i];
    expect_strides[i - 1] = strides;
  }
  return expect_strides == t->stride();
}

BaseTensorPtr ToContiguous(const BaseTensorPtr &t) {
  MS_LOG(WARNING) << "Call op contiguous for tensor " << t->ToString();
  return mindspore::kernel::pyboost::contiguous(t);
}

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

  a.deviceData = GetDataPtr(t);
  auto &tensor_data = t->data();
  if (tensor_data.const_data() != nullptr) {
    a.hostData = tensor_data.data();
  }

  return a;
}

ParamSetter &ParamSetter::Input(const BaseTensorPtr &tensor) {
  if (tensor == nullptr) {
    variantPack.inTensors.push_back(atb::Tensor());
    return *this;
  }
  BaseTensorPtr newTensor = tensor;
  // if (torch_npu::utils::is_npu(newTensor)) {
  //     newTensor = FormatTrans(tensor);
  // }
  // if(!newTensor.is_contiguous()) {
  //     newTensor = newTensor.contiguous();
  // }
  variantPack.inTensors.push_back(AtbTensor(newTensor));
  return *this;
}

ParamSetter &ParamSetter::Input(const std::optional<BaseTensorPtr> &tensor) {
  if (!tensor.has_value()) {
    variantPack.inTensors.push_back(atb::Tensor());
    return *this;
  }
  return Input(tensor.value());
}

ParamSetter &ParamSetter::Output(const BaseTensorPtr &output) {
  variantPack.outTensors.push_back(AtbTensor(output));
  return *this;
}

class ContextManager {
 public:
  static ContextManager &GetInstance() {
    static ContextManager instance;
    return instance;
  }
  atb::Context *GetContext(void *stream) {
    auto &ctx = ctx_map_[stream];
    if (ctx == nullptr) {
      auto st = atb::CreateContext(&ctx);
      CHECK_ATB_RET("", st, CreateContext);
      st = ctx->SetExecuteStream(static_cast<aclrtStream>(stream));
      CHECK_ATB_RET("", st, SetExecuteStream);
    }
    return ctx;
  }
  ~ContextManager() {
    for (auto &iter : ctx_map_) {
      auto st = atb::DestroyContext(iter.second);
      CHECK_ATB_RET("", st, DestroyContext);
    }
  }
  ContextManager(const ContextManager &) = delete;
  ContextManager &operator=(const ContextManager &) = delete;

 private:
  ContextManager() = default;
  std::unordered_map<void *, atb::Context *> ctx_map_;
};

BaseTensorPtrList RemoveNull(const BaseTensorPtrList &inputs) {
  BaseTensorPtrList inputs_no_null;
  inputs_no_null.reserve(inputs.size());
  for (auto &inp : inputs) {
    if (inp != nullptr) {
      inputs_no_null.emplace_back(inp);
    }
  }
  return inputs_no_null;
}

BaseTensorPtrList FilterNoAddr(const BaseTensorPtrList &tensors) {
  BaseTensorPtrList result;
  result.reserve(tensors.size());
  for (auto &inp : tensors) {
    if (inp != nullptr && inp->device_address() == nullptr) {
      result.emplace_back(inp);
    }
  }
  return result;
}

void MsRunAtbOp(atb::Operation *op, const BaseTensorPtrList &inputs, const BaseTensorPtrList &outputs) {
  MS_EXCEPTION_IF_NULL(op);
  ProfilerRecorder profiler(mindspore::runtime::ProfilerModule::kPynative, mindspore::runtime::ProfilerEvent::kRunOp,
                            op->GetName());
  auto stream_id = PyBoostUtils::cur_stream_id();
  auto device_context = mindspore::runtime::OpRunner::GetDeviceContext("Ascend");
  auto inputs_no_null = RemoveNull(inputs);
  for (auto &inp : inputs_no_null) {
    if (!CheckDataContiguous(inp)) {
      inp = ToContiguous(inp);
    }
  }
  PyBoostUtils::PrepareOpInputs(device_context, stream_id, inputs_no_null);
  PyBoostUtils::PrepareOpOutputs(device_context, stream_id, FilterNoAddr(outputs));

  auto launch_func = [inputs, outputs, op, stream_id, device_context]() {
    auto op_name = op->GetName();
    ProfilerRecorder profiler(mindspore::runtime::ProfilerModule::kPynative,
                              mindspore::runtime::ProfilerEvent::kPyNativeLaunchTask, op_name);
    ParamSetter paramsetter;
    {
      ProfilerRecorder inner_profiler(mindspore::runtime::ProfilerModule::kPynative,
                                      mindspore::runtime::ProfilerEvent::kPyNativeLaunchTask,
                                      op_name + "_1_ParamSetter");
      for (size_t i = 0; i < inputs.size(); i++) {
        ProfilerRecorder inner_profiler(mindspore::runtime::ProfilerModule::kPynative,
                                        mindspore::runtime::ProfilerEvent::kPyNativeLaunchTask,
                                        op_name + "_1_ParamSetter_Input_" + std::to_string(i));
        paramsetter.Input(inputs[i]);
      }
      for (size_t i = 0; i < outputs.size(); i++) {
        ProfilerRecorder inner_profiler(mindspore::runtime::ProfilerModule::kPynative,
                                        mindspore::runtime::ProfilerEvent::kPyNativeLaunchTask,
                                        op_name + "_1_ParamSetter_Output_" + std::to_string(i));
        paramsetter.Output(outputs[i]);
      }
    }
    atb::Status st;

    // atb::Context *context = nullptr;
    // {
    //   ProfilerRecorder inner_profiler(mindspore::runtime::ProfilerModule::kPynative,
    //                                   mindspore::runtime::ProfilerEvent::kPyNativeLaunchTask,
    //                                   op_name + "_2_CreateContext");
    //   st = atb::CreateContext(&context);
    //   CHECK_ATB_RET(op, st, CreateContext);
    //   MS_EXCEPTION_IF_NULL(context);
    // }
    // {
    //   ProfilerRecorder inner_profiler(mindspore::runtime::ProfilerModule::kPynative,
    //                                   mindspore::runtime::ProfilerEvent::kPyNativeLaunchTask,
    //                                   op_name + "_3_SetExecuteStream");
    //   context->SetExecuteStream(static_cast<aclrtStream>(device_context->device_res_manager_->GetStream(stream_id)));
    // }
    atb::Context *context = nullptr;
    {
      ProfilerRecorder inner_profiler(mindspore::runtime::ProfilerModule::kPynative,
                                      mindspore::runtime::ProfilerEvent::kPyNativeLaunchTask,
                                      op_name + "_2_GetContext");
      context = ContextManager::GetInstance().GetContext(device_context->device_res_manager_->GetStream(stream_id));
      MS_EXCEPTION_IF_NULL(context);
    }

    uint64_t workspaceSize = 0;
    {
      ProfilerRecorder inner_profiler(mindspore::runtime::ProfilerModule::kPynative,
                                      mindspore::runtime::ProfilerEvent::kPyNativeLaunchTask, op_name + "_4_SetUp");
      st = op->Setup(paramsetter.variantPack, workspaceSize, context);
      CHECK_ATB_RET(op, st, Setup);
    }

    void *workspace = nullptr;
    MemBlockPtr ws_mng = nullptr;
    if (workspaceSize > 0) {
      ProfilerRecorder inner_profiler(mindspore::runtime::ProfilerModule::kPynative,
                                      mindspore::runtime::ProfilerEvent::kPyNativeLaunchTask, op_name + "_5_MemBlock");
      ws_mng = std::make_shared<MemBlock>(device_context, workspaceSize, stream_id);
      workspace = ws_mng->ptr_;
    }
    {
      ProfilerRecorder inner_profiler(mindspore::runtime::ProfilerModule::kPynative,
                                      mindspore::runtime::ProfilerEvent::kPyNativeLaunchTask, op_name + "_6_Execute");
      st = op->Execute(paramsetter.variantPack, (uint8_t *)workspace, workspaceSize, context);
      CHECK_ATB_RET(op, st, Execute);
    }
    bool sync = false;
    {
      ProfilerRecorder inner_profiler(mindspore::runtime::ProfilerModule::kPynative,
                                      mindspore::runtime::ProfilerEvent::kPyNativeLaunchTask,
                                      op_name + "_7_launch_blocking");
      sync = mindspore::runtime::RuntimeConf::GetInstance()->launch_blocking();
    }
    if (sync) {
      ProfilerRecorder inner_profiler(mindspore::runtime::ProfilerModule::kPynative,
                                      mindspore::runtime::ProfilerEvent::kPyNativeLaunchTask,
                                      op_name + "_8_SyncAllStreams");
      if (!mindspore::device::ascend::AscendStreamMng::GetInstance().SyncAllStreams()) {
        MS_LOG(EXCEPTION) << "SyncStream failed for op " << op_name;
      }
    }
    // {
    //   ProfilerRecorder inner_profiler(mindspore::runtime::ProfilerModule::kPynative,
    //                                   mindspore::runtime::ProfilerEvent::kPyNativeLaunchTask,
    //                                   op_name + "_9_DestroyOperation");
    //   st = atb::DestroyOperation(op);
    //   CHECK_ATB_RET(op, st, DestroyOperation);
    // }
    // {
    //   ProfilerRecorder inner_profiler(mindspore::runtime::ProfilerModule::kPynative,
    //                                   mindspore::runtime::ProfilerEvent::kPyNativeLaunchTask,
    //                                   op_name + "_10_DestroyContext");
    //   st = atb::DestroyContext(context);
    //   CHECK_ATB_RET(op, st, DestroyContext);
    // }
  };

  PyBoostUtils::DispatchRun(std::make_shared<mindspore::runtime::PyBoostDeviceTask>(
    [stream_id, device_context, inputs_no_null, outputs, launch_func]() {
      PyBoostUtils::MallocOpInputs(device_context, inputs_no_null);
      PyBoostUtils::MallocOpOutputs(device_context, RemoveNull(outputs));
      mindspore::runtime::OpExecutor::DispatchLaunchTask(launch_func);
    }));
}
