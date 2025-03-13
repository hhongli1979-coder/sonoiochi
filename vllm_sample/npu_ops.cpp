#include <iostream>
#include <vector>
#include <pybind11/pybind11.h>
#include "ir/tensor.h"
#include "acl/acl.h"
#include "kernel_entry.h"

#include "ms_extension.h"
#include "mindspore/ccsrc/pyboost/pyboost_utils.h"
#include "mindspore/ccsrc/pyboost/op_runner.h"
#include "mindspore/ccsrc/debug/profiler/profiler.h"
#include "runtime/pynative/op_runner.h"
#include "runtime/pynative/op_executor.h"
#include "mindspore/ccsrc/include/common/runtime_conf/runtime_conf.h"
#include "mindspore/ccsrc/runtime/pynative/task/device_task.h"
#include "mindspore/ccsrc/plugin/res_manager/ascend/stream_manager/ascend_stream_manager.h"

using BaseTensor = mindspore::tensor::BaseTensor;
using BaseTensorPtr = mindspore::tensor::BaseTensorPtr;

uint8_t *GetDataPtr(const BaseTensorPtr &t) {
  return static_cast<uint8_t *>(t->device_address()->GetMutablePtr()) + t->data().itemsize() * t->storage_offset();
}

// void AdvStepFlash(TensorPtr sampledTokenIds, TensorPtr blockTables, TensorPtr seqLensInput, TensorPtr inputTokens,
//                   TensorPtr inputPositions, TensorPtr seqLensOut, TensorPtr slotMapping, int32_t num_seqs,
//                   int32_t block_size, int32_t block_tables_stride, void *aclStream) {
//   uint32_t blockDims = 1;
//   void *l2ctrl = nullptr;

//   uint8_t *sampledTokenIdsPtr = GetDataPtr(sampledTokenIds);
//   uint8_t *blockTablesPtr = GetDataPtr(blockTables);
//   uint8_t *seqLensInputPtr = GetDataPtr(seqLensInput);
//   uint8_t *inputTokensPtr = GetDataPtr(inputTokens);
//   uint8_t *inputPositionsPtr = GetDataPtr(inputPositions);
//   uint8_t *seqLensOutPtr = GetDataPtr(seqLensOut);
//   uint8_t *slotMappingPtr = GetDataPtr(slotMapping);

// #if PERF_TEST
//   constexpr int ITERS = 10000;
//   auto start = std::chrono::steady_clock::now();
//   for (int i = 0; i < ITERS; ++i) {
// #endif

//     AdvStepFlashKernelEntry(blockDims, l2ctrl, aclStream, sampledTokenIdsPtr, blockTablesPtr, seqLensInputPtr,
//                             inputTokensPtr, inputPositionsPtr, seqLensOutPtr, slotMappingPtr, num_seqs, block_size,
//                             block_tables_stride);

// #if PERF_TEST
//   }
//   aclrtSynchronizeStream(aclStream);
//   auto end = std::chrono::steady_clock::now();
//   printf("AdvStepFlash time: %0.3f us",
//          std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / float(ITERS));
// #endif
// }

using PyBoostUtils = mindspore::kernel::pyboost::PyBoostUtils;

void AdvStepFlashAscendC(BaseTensorPtr sampledTokenIds, BaseTensorPtr blockTables, BaseTensorPtr seqLensInput,
                         BaseTensorPtr inputTokens, BaseTensorPtr inputPositions, BaseTensorPtr seqLensOut,
                         BaseTensorPtr slotMapping, int32_t num_seqs, int32_t block_size, int32_t block_tables_stride) {
  auto stream_id = PyBoostUtils::cur_stream_id();
  auto device_context = mindspore::runtime::OpRunner::GetDeviceContext("Ascend");
  PyBoostUtils::PrepareOpInputs(device_context, stream_id, sampledTokenIds, blockTables, seqLensInput, inputTokens,
                                inputPositions, seqLensOut, slotMapping);
  //   PyBoostUtils::PrepareOpOutputs(device_context, stream_id, outputs);
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([=]() {
    PyBoostUtils::MallocOpInputs(device_context, sampledTokenIds, blockTables, seqLensInput, inputTokens,
                                 inputPositions, seqLensOut, slotMapping);
    //   PyBoostUtils::MallocOpOutputs(device_context, outputs);

    uint8_t *sampledTokenIdsPtr = GetDataPtr(sampledTokenIds);
    uint8_t *blockTablesPtr = GetDataPtr(blockTables);
    uint8_t *seqLensInputPtr = GetDataPtr(seqLensInput);
    uint8_t *inputTokensPtr = GetDataPtr(inputTokens);
    uint8_t *inputPositionsPtr = GetDataPtr(inputPositions);
    uint8_t *seqLensOutPtr = GetDataPtr(seqLensOut);
    uint8_t *slotMappingPtr = GetDataPtr(slotMapping);
    auto aclStream = device_context->device_res_manager_->GetStream(stream_id);

    mindspore::runtime::OpExecutor::DispatchLaunchTask([=]() {
      uint32_t blockDims = 1;
      void *l2ctrl = nullptr;
      AdvStepFlashKernelEntry(blockDims, l2ctrl, aclStream, sampledTokenIdsPtr, blockTablesPtr, seqLensInputPtr,
                              inputTokensPtr, inputPositionsPtr, seqLensOutPtr, slotMappingPtr, num_seqs, block_size,
                              block_tables_stride);
    });
  }));
}

PYBIND11_MODULE(MS_EXTENSION_NAME, m) {
  m.def("adv_step_flash", &AdvStepFlashAscendC, "adv_step_flash_ascendc", pybind11::arg("sampledTokenIds"),
        pybind11::arg("blockTables"), pybind11::arg("seqLensInput"), pybind11::arg("inputTokens"),
        pybind11::arg("inputPositions"), pybind11::arg("seqLensOut"), pybind11::arg("slotMapping"),
        pybind11::arg("num_seqs"), pybind11::arg("block_size"), pybind11::arg("block_tables_stride"));
}
