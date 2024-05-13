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
#include "debug/data_dump/ascend_tensor_statistic.h"
#include <memory>
#include <string>
#include <vector>
#include "debug/debug_services.h"
#include "include/backend/debug/common/csv_writer.h"
#include "include/common/debug/common.h"
#include "include/backend/debug/data_dump/dump_utils.h"
#include "debug/debugger/debugger_utils.h"

namespace mindspore {

namespace {
constexpr auto kInput = "input";
constexpr auto kOutput = "output";
constexpr auto kCsvHeader =
  "Op Type,Op Name,Task ID,Stream ID,Timestamp,IO,Slot,Data Size,Data Type,Shape,Max Value,Min Value,Avg Value,"
  "Count\n";
constexpr auto kCsvFileName = "statistic.csv";

}  // namespace

namespace runtime {

string TensorToString(TensorPtr tensor) {
  if (!tensor) {
    return "0";
  }
  return tensor->data().ToString(tensor->data_type(), tensor->shape(), false);
}

double parseDouble(const std::string &str) {
  MS_LOG(WARNING) << "STR IS " << str;
  return std::stod(str);
}

DeviceAddressPtr StatisticKernel::GenerateDeviceAddress(const uint32_t &stream_id, const size_t &mem_size,
                                                        const TypeId &dtype_id, const ShapeVector &shape,
                                                        const ValuePtr &value) {
  auto addr = device_context_->device_res_manager_->AllocateMemory(mem_size, stream_id);
  MS_EXCEPTION_IF_NULL(addr);

  auto tensor = std::make_shared<kernel::KernelTensor>(addr, mem_size, Format::DEFAULT_FORMAT, dtype_id, shape,
                                                       device_context_->device_context_key().device_name_,
                                                       device_context_->device_context_key().device_id_);
  tensor->set_stream_id(stream_id);
  tensor->SetType(std::make_shared<TensorType>(TypeIdToType(dtype_id)));
  tensor->SetShape(std::make_shared<abstract::TensorShape>(shape));
  if (value) {
    tensor->SetValue(value);
  }
  return device_context_->device_res_manager_->CreateDeviceAddress(tensor);
}

TensorPtr StatisticKernel::SyncDeviceToHostTensor(DeviceAddressPtr device_addr) {
  MS_EXCEPTION_IF_NULL(device_addr);
  auto kernel_tensor = device_addr->kernel_tensor();
  MS_EXCEPTION_IF_NULL(kernel_tensor);
  auto dtype_id = kernel_tensor->dtype_id();
  auto shape_vec = kernel_tensor->GetShapeVector();

  mindspore::tensor::TensorPtr out_tensor = std::make_shared<tensor::Tensor>(dtype_id, shape_vec);
  auto ret_sync = device_addr->SyncDeviceToHost(UnitSizeInBytes(dtype_id), out_tensor->data_c());
  if (!ret_sync) {
    MS_LOG(EXCEPTION) << "Convert format or Copy device mem to host failed";
    return nullptr;
  }
  return out_tensor;
}

DeviceAddressPtr StatisticKernel::GetWorkSpaceDeviceAddress(const uint32_t stream_id,
                                                            const vector<KernelTensor *> &inputs,
                                                            const vector<KernelTensor *> &outputs) {
  auto ret = kernel_mod_->Resize(inputs, outputs);
  if (ret) {
    MS_LOG(EXCEPTION) << "Call Resize error, error id is " << ret;
  }
  auto work_space = kernel_mod_->GetWorkspaceSizeList();
  if (!work_space.empty() && work_space[0] != 0) {
    return runtime::DeviceAddressUtils::CreateWorkspaceAddress(device_context_, stream_id, work_space[0]);
  }
  return nullptr;
}

DeviceAddressPtr StatisticKernel::GetOutputDeviceAddress(const uint32_t stream_id, TypeId dtype_id) {
  ShapeVector shape_vec = {};
  return GenerateDeviceAddress(stream_id, UnitSizeInBytes(dtype_id), dtype_id, shape_vec);
}

void StatisticKernel::PrintTensorInfo(KernelTensor *kernel_tensor, const string &info) {
  MS_LOG(WARNING) << info;
  MS_LOG(WARNING) << "type id is " << kernel_tensor->type_id();
  MS_LOG(WARNING) << "type is " << TypeIdToString(kernel_tensor->type_id());
  MS_LOG(WARNING) << "dtype id is " << kernel_tensor->dtype_id();
  MS_LOG(WARNING) << "dtype is " << TypeIdToString(kernel_tensor->dtype_id());
  MS_LOG(WARNING) << "shape is " << kernel_tensor->GetShapeVector();
  MS_LOG(WARNING) << "size is " << kernel_tensor->size();
  if (kernel_tensor->device_ptr()) {
    MS_LOG(WARNING) << "device ptr" << kernel_tensor->device_ptr();
  }
}

TensorPtr StatisticKernel::SyncExecKernel(const uint32_t stream_id, KernelTensor *input,
                                          const DeviceContext *device_context) {
  MS_EXCEPTION_IF_NULL(input);
  vector<KernelTensor *> inputs{input};
  auto output_addr = GetOutputDeviceAddress(stream_id, input->dtype_id());
  MS_EXCEPTION_IF_NULL(output_addr);
  MS_EXCEPTION_IF_NULL(kernel_mod_);

  void *stream_ptr = device_context_->device_res_manager_->GetStream(stream_id);
  MS_EXCEPTION_IF_NULL(stream_ptr);
  auto workspace_addr = GetWorkSpaceDeviceAddress(stream_id, {input}, {output_addr->kernel_tensor().get()});
  bool ret = false;
  if (workspace_addr) {
    ret = kernel_mod_->Launch(inputs, {workspace_addr->kernel_tensor().get()}, {output_addr->kernel_tensor().get()},
                              stream_ptr);
  } else {
    ret = kernel_mod_->Launch(inputs, {}, {output_addr->kernel_tensor().get()}, stream_ptr);
  }
  if (!ret) {
    MS_LOG(EXCEPTION) << "Call Resize error";
  }
  return SyncDeviceToHostTensor(output_addr);
}

DeviceAddressPtr MeanStatisticKernel::GetAxisDeviceAddress(const uint32_t stream_id, size_t dim) {
  vector<int64_t> axes(dim);
  for (size_t i = 0; i < dim; i++) {
    axes[i] = static_cast<int64_t>(i);
  }
  ShapeVector axes_shape{static_cast<int64_t>(dim)};
  size_t axisbytes = UnitSizeInBytes(kNumberTypeInt64) * dim;
  return GenerateDeviceAddress(stream_id, axisbytes, kNumberTypeInt64, axes_shape, MakeValue(axes));
}

DeviceAddressPtr MeanStatisticKernel::GetKeepDimsDeviceAddress(const uint32_t stream_id) {
  ShapeVector keepdims_shape = {};
  return GenerateDeviceAddress(stream_id, UnitSizeInBytes(kNumberTypeBool), kNumberTypeBool, keepdims_shape,
                               MakeValue(false));
}

DeviceAddressPtr MeanStatisticKernel::GetDtypeDeviceAddress(const uint32_t stream_id, const TypeId &dtype_id) {
  ShapeVector dtype_shape_vec = {1};
  return GenerateDeviceAddress(stream_id, UnitSizeInBytes(dtype_id), dtype_id, dtype_shape_vec);
}

TensorPtr MeanStatisticKernel::SyncExecKernel(const uint32_t stream_id, KernelTensor *input,
                                              const DeviceContext *device_context) {
  MS_EXCEPTION_IF_NULL(input);
  if (supported_dtype_.find(input->dtype_id()) == supported_dtype_.end()) {
    MS_LOG(WARNING) << "INPUT DTYPE IS NOT SUPPORT " << input->dtype_id();
    return nullptr;
  }
  vector<KernelTensor *> inputs{input};
  auto output_addr = GetOutputDeviceAddress(stream_id, input->dtype_id());
  MS_EXCEPTION_IF_NULL(output_addr);
  MS_EXCEPTION_IF_NULL(kernel_mod_);

  auto axis = GetAxisDeviceAddress(stream_id, input->GetShapeVector().size());
  MS_EXCEPTION_IF_NULL(axis);
  inputs.emplace_back(axis->kernel_tensor().get());

  auto keepdims = GetKeepDimsDeviceAddress(stream_id);
  inputs.emplace_back(keepdims->kernel_tensor().get());

  // dtype None, 7, , [], 0
  auto dtype = GetDtypeDeviceAddress(stream_id, input->dtype_id());
  inputs.emplace_back(dtype->kernel_tensor().get());

  void *stream_ptr = device_context_->device_res_manager_->GetStream(stream_id);
  MS_EXCEPTION_IF_NULL(stream_ptr);
  auto workspace_addr = GetWorkSpaceDeviceAddress(stream_id, inputs, {output_addr->kernel_tensor().get()});
  bool ret = false;
  if (workspace_addr) {
    ret = kernel_mod_->Launch(inputs, {workspace_addr->kernel_tensor().get()}, {output_addr->kernel_tensor().get()},
                              stream_ptr);
  } else {
    ret = kernel_mod_->Launch(inputs, {}, {output_addr->kernel_tensor().get()}, stream_ptr);
  }
  if (!ret) {
    MS_LOG(EXCEPTION) << "Call Resize error";
  }
  return SyncDeviceToHostTensor(output_addr);
}

}  // namespace runtime

ascend_tensor_stat::TensorStat GetKernelTensorStats(const DeviceContext *device_context, runtime::KernelTensor *tensor,
                                                    bool is_input, size_t slot, const string &full_name,
                                                    const string &kernel_name) {
  if (tensor == nullptr) {
    MS_LOG(WARNING) << "Tensor is nullptr, returning empty tensor statistics.";
    return ascend_tensor_stat::TensorStat();
  }
  static string max_op_name{ops::kNameMax};
  static string min_op_name{ops::kNameMin};
  static string mean_op_name{ops::kNameMeanExt};
  static runtime::StatisticKernel max_kernel(device_context, max_op_name);
  static runtime::StatisticKernel min_kernel(device_context, min_op_name);
  static runtime::MeanStatisticKernel mean_kernel(device_context);
  auto stream_id = tensor->stream_id();
  std::string max_value, min_value, avg_value;
  if (max_kernel.isSupportedDType(tensor)) {
    max_value = runtime::TensorToString(max_kernel.SyncExecKernel(stream_id, tensor, device_context));
  }
  if (min_kernel.isSupportedDType(tensor)) {
    min_value = runtime::TensorToString(min_kernel.SyncExecKernel(stream_id, tensor, device_context));
  }
  if (mean_kernel.isSupportedDType(tensor)) {
    avg_value = runtime::TensorToString(mean_kernel.SyncExecKernel(stream_id, tensor, device_context));
  }
  // MS_LOG(WARNING) << "fullname is " << full_name << (is_input ? ", input, " : ", output, ")
  //                 << "shape = " << tensor->GetShapeVector() << "max_value is " << max_value << ", min_value is "
  //                 << min_value << ", avg_value is " << avg_value;
  auto vec = tensor->GetShapeVector();
  std::ostringstream sshape;
  sshape << "\"(";
  for (size_t i = 0; i < vec.size(); i++) {
    sshape << (i > 0 ? "," : "") << vec[i];
  }
  sshape << ")\"";
  string shape{sshape.str()};
  uint64_t timestamp = Common::GetTimeStamp();
  ascend_tensor_stat::TensorStat stat(kernel_name, full_name, 0, stream_id, timestamp, (is_input ? "input" : "output"),
                                      slot, 0, TypeIdToString(tensor->dtype_id()), shape, max_value, min_value,
                                      avg_value, 0);
  return stat;
}

void DumpKernelTensorStats(const DeviceContext *device_context, vector<runtime::KernelTensor *> tensors, bool is_input,
                           const string &full_name, const string &kernel_name) {
  for (size_t i = 0; i < tensors.size(); ++i) {
    auto stat = GetKernelTensorStats(device_context, tensors[i], is_input, i, full_name, kernel_name);
    uint32_t rank_id = GetRankId();
    string filename = GenerateDumpPath(0, rank_id) + "/" + kCsvFileName;
    CsvWriter csv;
    if (!csv.OpenFile(filename, kCsvHeader)) {
      MS_LOG(WARNING) << "filename is " << filename;
      MS_LOG(WARNING) << "Open statistic dump file failed, skipping current statistics";
      return;
    }
    csv.WriteToCsv(stat.type_);
    csv.WriteToCsv(stat.name_);
    csv.WriteToCsv(stat.task_id_);
    csv.WriteToCsv(stat.stream_id_);
    csv.WriteToCsv(stat.timestamp_);
    csv.WriteToCsv(stat.io_);
    csv.WriteToCsv(stat.slot_);
    csv.WriteToCsv(stat.data_size_);
    csv.WriteToCsv(stat.data_type_);
    csv.WriteToCsv(stat.shape_);
    csv.WriteToCsv(stat.max_value_);
    csv.WriteToCsv(stat.min_value_);
    csv.WriteToCsv(stat.avg_value_);
    csv.WriteToCsv(stat.count_, true);
    csv.CloseFile();
  }
}

}  // namespace mindspore
