/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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

#include "extendrt/delegate/ascend_acl/model_process.h"
#include <sys/time.h>
#include <utility>
#include <algorithm>
#include <map>
#include <thread>
#include "common/log_adapter.h"
#include "src/common/utils.h"
#include "src/common/log_util.h"
#include "extendrt/delegate/ascend_acl/acl_mem_manager.h"
#include "extendrt/delegate/ascend_acl/acl_allocator.h"
#include "mindspore/core/include/mindapi/base/type_id.h"

#include "plugin/res_manager/ascend/symbol_interface/acl_base_symbol.h"
#include "plugin/res_manager/ascend/symbol_interface/acl_mdl_symbol.h"
#include "plugin/res_manager/ascend/symbol_interface/acl_rt_symbol.h"
#include "plugin/res_manager/ascend/symbol_interface/acl_symbol.h"
#include "plugin/res_manager/ascend/symbol_interface/symbol_utils.h"

namespace mindspore {
namespace {
constexpr size_t kBatchSizeNum = 1;
constexpr size_t kImageSizeHwNum = 2;
constexpr char kINFOLogLevel = '1';
constexpr char kDEBUGLogLevel = '0';
}  // namespace
static TypeId TransToDataType(aclDataType data_type) {
  static const std::map<aclDataType, enum TypeId> data_type_map = {
    {ACL_FLOAT16, TypeId::kNumberTypeFloat16}, {ACL_FLOAT, TypeId::kNumberTypeFloat32},
    {ACL_BF16, TypeId::kNumberTypeBFloat16},   {ACL_DOUBLE, TypeId::kNumberTypeFloat64},
    {ACL_INT8, TypeId::kNumberTypeInt8},       {ACL_INT16, TypeId::kNumberTypeInt16},
    {ACL_INT32, TypeId::kNumberTypeInt32},     {ACL_INT64, TypeId::kNumberTypeInt64},
    {ACL_UINT8, TypeId::kNumberTypeUInt8},     {ACL_UINT16, TypeId::kNumberTypeUInt16},
    {ACL_UINT32, TypeId::kNumberTypeUInt32},   {ACL_UINT64, TypeId::kNumberTypeUInt64},
    {ACL_BOOL, TypeId::kNumberTypeBool},
  };
  auto it = data_type_map.find(data_type);
  if (it == data_type_map.end()) {
    return TypeId::kNumberTypeEnd;
  } else {
    return it->second;
  }
}

ModelProcess::~ModelProcess() {
  if (dynamic_dims_ != nullptr) {
    delete[] dynamic_dims_;
    dynamic_dims_ = nullptr;
  }
}

Status ModelProcess::PreInitModelResource() {
  model_desc_ = CALL_ASCEND_API(aclmdlCreateDesc);
  aclError acl_ret = CALL_ASCEND_API(aclmdlGetDesc, model_desc_, infer_id_);
  if (acl_ret != ACL_ERROR_NONE) {
    MS_LOG(ERROR) << "Read model desc failed, ret = " << acl_ret;
    return kLiteError;
  }
  dynamic_shape_options_.batch_size = GetDynamicBatch();
  dynamic_shape_options_.image_size = GetDynamicImage();
  dynamic_shape_options_.dynamic_dims = GetDynamicDims();
  if (!CheckAndSetDynFlag()) {
    MS_LOG(ERROR) << "Check and set dynamic flag failed";
    return kLiteError;
  }
  if (!InitInputsBuffer()) {
    MS_LOG(ERROR) << "Create input buffer failed.";
    return kLiteError;
  }
  if (!InitOutputsBuffer()) {
    MS_LOG(ERROR) << "Create output buffer failed.";
    return kLiteError;
  }
  if (is_dynamic_input_) {
    data_input_num_ = input_infos_.size();
    return kSuccess;
  }
  data_input_num_ = input_infos_.size();
  if (IsDynamicShape() && data_input_num_ > 0) {
    data_input_num_ -= 1;
  }

  dynamic_shape_options_.input_format = GetInputFormat();
  dynamic_shape_options_.input_shapes = GetInputShape();

  if (!dyn_shape_proc_.Init(dynamic_shape_options_)) {
    MS_LOG(ERROR) << "Init DynShapeProcess failed.";
    return kLiteError;
  }
  return kSuccess;
}

std::set<uint64_t> ModelProcess::GetDynamicBatch() {
  if (model_desc_ == nullptr) {
    MS_LOG(ERROR) << " Model desc is nullptr.";
    return std::set<uint64_t>();
  }
  aclmdlBatch dynamic_batch;
  if (CALL_ASCEND_API(aclmdlGetDynamicBatch, model_desc_, &dynamic_batch) != ACL_SUCCESS) {
    MS_LOG(ERROR) << "Failed to get dynamic batch.";
    return std::set<uint64_t>();
  }
  size_t batch_count = dynamic_batch.batchCount;
  if (batch_count > ACL_MAX_BATCH_NUM) {
    MS_LOG(ERROR) << "Real batch count " << batch_count << " is larger than max " << ACL_MAX_BATCH_NUM;
    return std::set<uint64_t>();
  }
  std::set<uint64_t> batch;
  for (size_t i = 0; i < dynamic_batch.batchCount; ++i) {
    batch.insert(dynamic_batch.batch[i]);
  }
  return batch;
}

std::pair<aclmdlIODims *, size_t> ModelProcess::GetDynamicDims() {
  if (model_desc_ == nullptr) {
    MS_LOG(ERROR) << " Model desc is nullptr.";
    return std::make_pair(nullptr, 0);
  }
  size_t gear_conut = 0;
  auto ret = CALL_ASCEND_API(aclmdlGetInputDynamicGearCount, model_desc_, -1, &gear_conut);
  if (ret != ACL_SUCCESS) {
    MS_LOG(ERROR) << "aclmdlGetInputDynamicGearCount failed.";
    return std::make_pair(nullptr, 0);
  }
  MS_LOG(INFO) << "gear_conut is: " << gear_conut;
  if (gear_conut == 0) {
    MS_LOG(INFO) << "gear_conut is zero";
    return std::make_pair(nullptr, 0);
  }
  dynamic_dims_ = new aclmdlIODims[gear_conut];
  if (dynamic_dims_ == nullptr) {
    MS_LOG(ERROR) << "new aclmldIODims failed.";
    return std::make_pair(nullptr, 0);
  }
  if (CALL_ASCEND_API(aclmdlGetInputDynamicDims, model_desc_, -1, dynamic_dims_, gear_conut) != ACL_SUCCESS) {
    MS_LOG(ERROR) << "aclmdlGetInputDynamicDims failed.";
    delete[] dynamic_dims_;
    dynamic_dims_ = nullptr;
    return std::make_pair(nullptr, 0);
  }
  return std::make_pair(dynamic_dims_, gear_conut);
}

std::set<std::pair<uint64_t, uint64_t>> ModelProcess::GetDynamicImage() {
  if (model_desc_ == nullptr) {
    MS_LOG(ERROR) << " Model desc is nullptr.";
    return std::set<std::pair<uint64_t, uint64_t>>();
  }
  aclmdlHW dynamic_hw;
  if (CALL_ASCEND_API(aclmdlGetDynamicHW, model_desc_, 0, &dynamic_hw) != ACL_SUCCESS) {
    MS_LOG(ERROR) << "Failed to get dynamic hw.";
    return std::set<std::pair<uint64_t, uint64_t>>();
  }
  size_t hw_count = dynamic_hw.hwCount;
  if (hw_count > ACL_MAX_HW_NUM) {
    MS_LOG(ERROR) << "Real hw count " << hw_count << " is larger than max " << ACL_MAX_HW_NUM;
    return std::set<std::pair<uint64_t, uint64_t>>();
  }
  std::set<std::pair<uint64_t, uint64_t>> image;
  for (size_t i = 0; i < dynamic_hw.hwCount; ++i) {
    image.insert(std::pair<uint64_t, uint64_t>(dynamic_hw.hw[i][0], dynamic_hw.hw[i][1]));
  }
  return image;
}

std::vector<Format> ModelProcess::GetInputFormat() {
  if (model_desc_ == nullptr) {
    MS_LOG(ERROR) << " Model desc is nullptr.";
    return std::vector<Format>();
  }
  std::vector<Format> input_formats;
  static const std::map<aclFormat, enum Format> acl_format_map = {
    {ACL_FORMAT_NCHW, NCHW}, {ACL_FORMAT_NHWC, NHWC}, {ACL_FORMAT_ND, NCHW}};
  for (size_t i = 0; i < data_input_num_; ++i) {
    aclFormat format = aclmdlGetInputFormat(model_desc_, i);
    auto iter = acl_format_map.find(format);
    if (iter != acl_format_map.end()) {
      input_formats.emplace_back(iter->second);
    } else {
      MS_LOG(INFO) << "aclFormat " << format << " not found in map, please double check and add...using default format";
      input_formats.emplace_back(DEFAULT_FORMAT);
    }
    MS_LOG(DEBUG) << "Format of Input " << i << " is " << static_cast<int32_t>(format);
  }
  return input_formats;
}

std::vector<Format> ModelProcess::GetOutputFormat() {
  if (model_desc_ == nullptr) {
    MS_LOG(ERROR) << " Model desc is nullptr.";
    return std::vector<Format>();
  }
  std::vector<Format> output_formats;
  static const std::map<aclFormat, enum Format> acl_format_map = {
    {ACL_FORMAT_NCHW, NCHW}, {ACL_FORMAT_NHWC, NHWC}, {ACL_FORMAT_ND, NCHW}};
  for (size_t i = 0; i < output_infos_.size(); ++i) {
    aclFormat format = CALL_ASCEND_API(aclmdlGetOutputFormat, model_desc_, i);
    auto iter = acl_format_map.find(format);
    if (iter != acl_format_map.end()) {
      output_formats.emplace_back(iter->second);
    } else {
      MS_LOG(INFO) << "aclFormat " << format << " not found in map, please double check and add...using default format";
      output_formats.emplace_back(DEFAULT_FORMAT);
    }
    MS_LOG(DEBUG) << "Format of Output " << i << " is " << static_cast<int32_t>(format);
  }
  return output_formats;
}

const std::vector<TypeId> ModelProcess::GetOutputDataType() {
  std::vector<TypeId> data_types;
  for (size_t i = 0; i < output_infos_.size(); ++i) {
    TypeId data_type = TransToDataType(output_infos_[i].data_type);
    data_types.emplace_back(data_type);
  }
  return data_types;
}

const std::vector<ShapeVector> ModelProcess::GetOutputShape() {
  std::vector<ShapeVector> shapes;
  for (size_t i = 0; i < output_infos_.size(); ++i) {
    shapes.emplace_back(output_infos_[i].dims);
  }
  return shapes;
}

const std::vector<ShapeVector> ModelProcess::GetInputShape() {
  std::vector<ShapeVector> shapes;
  for (size_t i = 0; i < data_input_num_; ++i) {
    shapes.push_back(input_infos_[i].dims);
  }
  return shapes;
}

const std::vector<TypeId> ModelProcess::GetInputDataType() {
  std::vector<TypeId> data_types;
  for (size_t i = 0; i < data_input_num_; ++i) {
    TypeId data_type = TransToDataType(input_infos_[i].data_type);
    data_types.emplace_back(data_type);
  }
  return data_types;
}

Status ModelProcess::CheckAndSetDynFlag() {
  aclError ret;
  size_t input_size = CALL_ASCEND_API(aclmdlGetNumInputs, model_desc_);
  for (size_t i = 0; i < input_size; ++i) {
    auto buffer_size = CALL_ASCEND_API(aclmdlGetInputSizeByIndex, model_desc_, i);
    aclmdlIODims input_dims;
    ret = CALL_ASCEND_API(aclmdlGetInputDimsV2, model_desc_, i, &input_dims);
    if (ret != ACL_ERROR_NONE) {
      MS_LOG(ERROR) << "Get input dims failed";
      return kLiteError;
    }
    for (size_t j = 0; j < input_dims.dimCount; ++j) {
      if (input_dims.dims[j] < 0) {
        if (buffer_size == 0) {
          is_dynamic_input_ = true;
          MS_LOG(INFO) << "The input of model is dynamic.";
          break;
        } else {
          if (!IsDynamicShape()) {
            is_dynamic_shape_range_ = true;
            MS_LOG(INFO) << "The input of model is dynamic shape range";
          }
        }
      }
    }
    if (is_dynamic_input_ || is_dynamic_shape_range_) {
      break;
    }
  }
  size_t output_size = CALL_ASCEND_API(aclmdlGetNumOutputs, model_desc_);
  for (size_t i = 0; i < output_size; ++i) {
    aclmdlIODims output_dims;
    ret = CALL_ASCEND_API(aclmdlGetOutputDims, model_desc_, i, &output_dims);
    if (ret != ACL_ERROR_NONE) {
      MS_LOG(ERROR) << "Get output dims failed";
      return kLiteError;
    }
    for (size_t j = 0; j < output_dims.dimCount; ++j) {
      if (output_dims.dims[j] < 0) {
        is_dynamic_output_ = true;
        MS_LOG(INFO) << "The output of model is dynamic.";
        return kSuccess;
      }
    }
  }
  return kSuccess;
}

Status ModelProcess::InitInputsBuffer() {
  aclError ret;
  inputs_ = CALL_ASCEND_API(aclmdlCreateDataset);
  if (inputs_ == nullptr) {
    MS_LOG(ERROR) << "Create input dataset failed";
    return kLiteError;
  }
  size_t input_size = CALL_ASCEND_API(aclmdlGetNumInputs, model_desc_);
  MS_LOG(INFO) << "input_size = " << input_size;
  for (size_t i = 0; i < input_size; ++i) {
    aclmdlIODims dims;
    // To get correct dims with static AIPP configured, same result as aclmdlGetInputDims without static AIPP
    if (is_dynamic_output_) {  // There is a bug for aclmdlGetInputDimsV2 when output is dynamic shape.
      ret = CALL_ASCEND_API(aclmdlGetInputDims, model_desc_, i, &dims);
    } else {
      ret = CALL_ASCEND_API(aclmdlGetInputDimsV2, model_desc_, i, &dims);
    }
    if (ret != ACL_ERROR_NONE) {
      MS_LOG(ERROR) << "Get input shape failed, ret = " << ret;
      return kLiteError;
    }
    auto buffer_size = CALL_ASCEND_API(aclmdlGetInputSizeByIndex, model_desc_, i);
    void *data_mem_buffer = nullptr;
    if (!is_dynamic_input_ && !CreateDataBuffer(&data_mem_buffer, buffer_size, inputs_)) {
      MS_LOG(ERROR) << "Add input data buffer failed, buffer size " << buffer_size;
      return kLiteError;
    }
    aclDataType data_type = CALL_ASCEND_API(aclmdlGetInputDataType, model_desc_, i);
    std::vector<int64_t> shape(dims.dims, dims.dims + dims.dimCount);
    std::string input_name = CALL_ASCEND_API(aclmdlGetInputNameByIndex, model_desc_, i);
    if (!is_dynamic_input_) {
      aclFormat input_format = CALL_ASCEND_API(aclmdlGetInputFormat, model_desc_, i);
      aclTensorDesc *desc = CALL_ASCEND_API(aclCreateTensorDesc, data_type, dims.dimCount, dims.dims, input_format);
      ret = CALL_ASCEND_API(aclmdlSetDatasetTensorDesc, inputs_, desc, i);
      (void)CALL_ASCEND_API(aclDestroyTensorDesc, desc);
      if (ret != ACL_ERROR_NONE) {
        MS_LOG(ERROR) << "aclmdlSetDatasetTensorDesc failed, ret = " << ret;
        return kLiteError;
      }
    }
    if (input_name.empty()) {
      MS_LOG(WARNING) << "Get name of input " << i << " failed.";
    }
    MS_LOG(INFO) << "Name of input " << i << " is " << input_name;
    input_infos_.emplace_back(
      AclTensorInfo{data_mem_buffer, data_mem_buffer, buffer_size, buffer_size, data_type, shape, input_name});
  }
  MS_LOG(INFO) << "Create model inputs success";
  return kSuccess;
}

Status ModelProcess::InitOutputsBuffer() {
  aclError ret;
  outputs_ = CALL_ASCEND_API(aclmdlCreateDataset);
  if (outputs_ == nullptr) {
    MS_LOG(ERROR) << "Create output dataset failed";
    return kLiteError;
  }
  size_t output_size = CALL_ASCEND_API(aclmdlGetNumOutputs, model_desc_);
  MS_LOG(INFO) << "Output_size = " << output_size;
  for (size_t i = 0; i < output_size; ++i) {
    aclmdlIODims dims;
    ret = CALL_ASCEND_API(aclmdlGetOutputDims, model_desc_, i, &dims);
    if (ret != ACL_ERROR_NONE) {
      MS_LOG(ERROR) << "Get output shape failed";
      return kSuccess;
    }
    bool is_dynamic_output = false;
    for (size_t dim_idx = 0; dim_idx < dims.dimCount; dim_idx++) {
      is_dynamic_output = (dims.dims[dim_idx] < 0) ? true : false;
    }
    size_t buffer_size = 0;
    if (!is_dynamic_output) {
      buffer_size = CALL_ASCEND_API(aclmdlGetOutputSizeByIndex, model_desc_, i);
    }
    void *data_mem_buffer = nullptr;
    if (!CreateDataBuffer(&data_mem_buffer, buffer_size, outputs_)) {
      MS_LOG(ERROR) << "Add output data buffer failed, buffer size " << buffer_size;
      return kLiteError;
    }
    aclFormat format = CALL_ASCEND_API(aclmdlGetOutputFormat, model_desc_, i);
    MS_LOG(DEBUG) << "The output format of om is " << format;
    aclDataType data_type = CALL_ASCEND_API(aclmdlGetOutputDataType, model_desc_, i);
    std::vector<int64_t> shape(dims.dims, dims.dims + dims.dimCount);
    if (is_dynamic_output) {
      shape = std::vector<int64_t>({-1});
    }
    std::string output_name = CALL_ASCEND_API(aclmdlGetOutputNameByIndex, model_desc_, i);
    if (output_name.empty()) {
      MS_LOG(WARNING) << "Get name of output " << i << " failed.";
    }
    MS_LOG(WARNING) << "Name of om output " << i << " is " << output_name << "Buffer size " << buffer_size;
    output_infos_.emplace_back(
      AclTensorInfo{data_mem_buffer, data_mem_buffer, buffer_size, buffer_size, data_type, shape, output_name});
  }
  MS_LOG(WARNING) << "output_infos_ size: " << output_infos_.size();
  MS_LOG(INFO) << "Create model output success.";
  return kSuccess;
}

Status ModelProcess::CreateDataBuffer(void **data_mem_buffer, size_t buffer_size, aclmdlDataset *dataset) {
  aclError ret;
  auto free_data_buffer = [this](void *dataMemBuffer) {
    if (!is_run_on_device_) {
      (void)CALL_ASCEND_API(aclrtFree, dataMemBuffer);
    } else {
      (void)CALL_ASCEND_API(aclrtFreeHost, dataMemBuffer);
    }
  };
  if (data_mem_buffer == nullptr) {
    MS_LOG(ERROR) << "Data mem buffer is nullptr.";
    return kLiteError;
  }
  // The model with dynamic input do not need to malloc the memory of output
  if (buffer_size != 0) {
    if (!is_run_on_device_) {
      ret = CALL_ASCEND_API(aclrtMalloc, data_mem_buffer, buffer_size, ACL_MEM_MALLOC_HUGE_FIRST);
      if (ret != ACL_ERROR_NONE) {
        MS_LOG(ERROR) << "Malloc device buffer failed , buffer size " << buffer_size;
        return kLiteError;
      }
    } else {
      ret = CALL_ASCEND_API(aclrtMallocHost, data_mem_buffer, buffer_size);
      if (ret != ACL_ERROR_NONE) {
        MS_LOG(ERROR) << "Malloc host buffer failed , buffer size " << buffer_size;
        return kLiteError;
      }
    }
  }
  auto data_buffer = CALL_ASCEND_API(aclCreateDataBuffer, *data_mem_buffer, buffer_size);
  if (data_buffer == nullptr) {
    MS_LOG(ERROR) << "Create Data Buffer failed";
    if (data_mem_buffer != nullptr) {
      free_data_buffer(*data_mem_buffer);
    }
    CALL_ASCEND_API(aclDestroyDataBuffer, data_buffer);
    return kLiteError;
  }
  ret = CALL_ASCEND_API(aclmdlAddDatasetBuffer, dataset, data_buffer);
  if (ret != ACL_ERROR_NONE) {
    MS_LOG(ERROR) << "add data buffer failed";
    if (data_mem_buffer != nullptr) {
      free_data_buffer(*data_mem_buffer);
    }
    CALL_ASCEND_API(aclDestroyDataBuffer, data_buffer);
    return kLiteError;
  }
  return kSuccess;
}

Status ModelProcess::DestroyInputsBuffer() {
  for (const auto &item : input_infos_) {
    if (item.device_data != nullptr) {
      if (!is_run_on_device_) {
        CALL_ASCEND_API(aclrtFree, item.device_data);
      } else {
        CALL_ASCEND_API(aclrtFreeHost, item.device_data);
      }
    }
    if (item.dynamic_acl_tensor_desc != nullptr) {
      CALL_ASCEND_API(aclDestroyTensorDesc, item.dynamic_acl_tensor_desc);
    }
  }
  input_infos_.clear();

  if (inputs_ == nullptr) {
    return kSuccess;
  }
  for (size_t i = 0; i < CALL_ASCEND_API(aclmdlGetDatasetNumBuffers, inputs_); i++) {
    auto dataBuffer = CALL_ASCEND_API(aclmdlGetDatasetBuffer, inputs_, i);
    CALL_ASCEND_API(aclDestroyDataBuffer, dataBuffer);
  }
  CALL_ASCEND_API(aclmdlDestroyDataset, inputs_);
  inputs_ = nullptr;
  return kSuccess;
}

Status ModelProcess::DestroyOutputsBuffer() {
  if (!is_dynamic_output_) {
    for (const auto &item : output_infos_) {
      if (item.device_data != nullptr) {
        if (!is_run_on_device_) {
          CALL_ASCEND_API(aclrtFree, item.device_data);
        } else {
          CALL_ASCEND_API(aclrtFreeHost, item.device_data);
        }
      }
    }
  }
  output_infos_.clear();

  if (outputs_ == nullptr) {
    return kSuccess;
  }
  for (size_t i = 0; i < CALL_ASCEND_API(aclmdlGetDatasetNumBuffers, outputs_); i++) {
    auto dataBuffer = CALL_ASCEND_API(aclmdlGetDatasetBuffer, outputs_, i);
    CALL_ASCEND_API(aclDestroyDataBuffer, dataBuffer);
  }
  CALL_ASCEND_API(aclmdlDestroyDataset, outputs_);
  outputs_ = nullptr;
  return kSuccess;
}

Status ModelProcess::PrepareMutiModelShare(const void *om_data, size_t om_data_size) {
//  size_t work_size = 0;
//  size_t weight_size = 0;
//  auto acl_ret = CALL_ASCEND_API(aclmdlQuerySizeFromMem, om_data, om_data_size, &work_size, &weight_size);
//  if (acl_ret != ACL_ERROR_NONE) {
//    MS_LOG(ERROR) << "Call aclmdlQuerySizeFromMem failed, ret = " << acl_ret;
//    return kLiteError;
//  }
//  MS_LOG(INFO) << "work_size: " << work_size << " weight_size: " << weight_size;
//  auto ret = AclMemManager::GetInstance().UpdateWorkspace(work_size, device_id_);
//  if (ret != lite::RET_OK) {
//    MS_LOG(ERROR) << "update workspace failed, ret = " << ret;
//    return kLiteError;
//  }
//  auto model_path = options_->model_path;
//  ret = AclMemManager::GetInstance().UpdateWeightspace(model_path, weight_size, device_id_);
//  if (ret != lite::RET_OK) {
//    MS_LOG(ERROR) << "update weightspace failed, ret = " << ret;
//    return kLiteError;
//  }
  return kSuccess;
}

Status ModelProcess::ShareWeightspaceProcess(const size_t &work_size) {
//  MS_LOG(INFO) << "Share weight space.";
//  auto model_path = options_->model_path;
//  auto ret = AclMemManager::GetInstance().GetModelWeightMem(&weight_ptr_, model_path, device_id_);
//  MS_CHECK_TRUE_MSG(ret == lite::RET_OK, kLiteError, "Get weight mem failed!");
//  if (work_size == 0) {
//    work_ptr_ = nullptr;
//  } else {
//    auto acl_ret = CALL_ASCEND_API(aclrtMalloc, &(work_ptr_), work_size, ACL_MEM_MALLOC_HUGE_FIRST);
//    if (acl_ret != ACL_ERROR_NONE) {
//      MS_LOG(ERROR) << "Call aclrtMalloc failed, err_code = " << acl_ret;
//      return kLiteError;
//    }
//  }
  return kSuccess;
}

Status ModelProcess::ShareWorkspaceProcess(const size_t &work_size, const size_t &weight_size) {
//  MS_LOG(INFO) << "Share work space.";
//  if (work_size == 0) {
//    MS_LOG(WARNING) << "Dynamic input model not support share workspace.";
//    work_ptr_ = nullptr;
//  } else {
//
//    auto ret = AclMemManager::GetInstance().GetModelWorkMem(&work_ptr_, device_id_, thread_id);
//    MS_CHECK_TRUE_MSG(ret == lite::RET_OK, kLiteError, "Get work mem failed!");
//  }
//  auto acl_ret = CALL_ASCEND_API(aclrtMalloc, &(weight_ptr_), weight_size, ACL_MEM_MALLOC_HUGE_FIRST);
//  if (acl_ret != ACL_ERROR_NONE) {
//    MS_LOG(ERROR) << "Call aclrtMalloc failed, err_code = " << acl_ret;
//    return kLiteError;
//  }
//  is_sharing_workspace_ = true;
  return kSuccess;
}

Status ModelProcess::ShareWorkspaceAndWeightspaceProcess(const size_t &work_size) {
  MS_LOG(INFO) << "Share workspace and weight space.";
  //   std::thread::id thread_id = std::this_thread::get_id();
  //   auto model_path = options_->model_path;
  //   auto ret = AclMemManager::GetInstance().GetModelWeightMem(&weight_ptr_, model_path, device_id_);
  //   MS_CHECK_TRUE_MSG(ret == lite::RET_OK, false, "Get weight mem failed!");
  //   if (work_size == 0) {
  //     work_ptr_ = nullptr;
  //     MS_LOG(WARNING) << "Dynamic input model not support share workspace.";
  //   } else {
  //     ret = AclMemManager::GetInstance().GetModelWorkMem(&work_ptr_, device_id_, thread_id);
  //     MS_CHECK_TRUE_MSG(ret == lite::RET_OK, false, "Get work mem failed!");
  //   }
  //   is_sharing_workspace_ = true;
  return kSuccess;
}

Status ModelProcess::Load(const void *om_data, size_t om_data_size) {
  if (loaded_) {
    MS_LOG(WARNING) << "Model has been loaded";
    return kSuccess;
  }
  MS_LOG(INFO) << "Start load model model.";
  // model load model
  MS_LOG(INFO) << "multi_model_sharing_mem_prepare: " << options_->multi_model_sharing_mem_prepare;
  MS_LOG(INFO) << "multi_model_sharing_mem: " << options_->multi_model_sharing_mem;
  if (options_->multi_model_sharing_mem_prepare) {
    MS_CHECK_TRUE_MSG(options_->is_bundle_model == false, kLiteError, "Update weight model don't support mem share!");
    auto ret = PrepareMutiModelShare(om_data, om_data_size);
    return ret;
  } else if (options_->multi_model_sharing_mem) {
    MS_CHECK_TRUE_MSG(options_->is_bundle_model == false, kLiteError, "Update weight model don't support mem share!");
    MS_LOG(INFO) << "using sharing mem by model group.";
    size_t work_size = 0;
    size_t weight_size = 0;
    auto acl_ret = CALL_ASCEND_API(aclmdlQuerySizeFromMem, om_data, om_data_size, &work_size, &weight_size);
    if (acl_ret != ACL_ERROR_NONE) {
      MS_LOG(ERROR) << "Call aclmdlQuerySizeFromMem failed, ret = " << acl_ret;
      return kLiteError;
    }
    if (options_->share_workspace) {
      if (!ShareWorkspaceProcess(work_size, weight_size)) {
        MS_LOG(ERROR) << "ShareWorkspaceProcess failed! work_size:" << work_size;
        return kLiteError;
      }
    } else if (options_->share_weightspace) {
      if (!ShareWeightspaceProcess(work_size)) {
        MS_LOG(ERROR) << "ShareWeightspaceProcess failed! work_size:" << work_size;
        return kLiteError;
      }
    } else if (options_->share_weightspace_workspace) {
      if (!ShareWorkspaceAndWeightspaceProcess(work_size)) {
        MS_LOG(ERROR) << "ShareWorkspaceAndWeightspaceProcess failed! work_size:" << work_size;
        return kLiteError;
      }
    } else {
      MS_LOG(ERROR) << "Please specify the sharing type!";
      return kLiteError;
    }
    acl_ret = CALL_ASCEND_API(aclmdlLoadFromMemWithMem, om_data, om_data_size, &model_id_, work_ptr_, work_size,
                              weight_ptr_, weight_size);
    if (acl_ret != ACL_ERROR_NONE) {
      MS_LOG(ERROR) << "Call aclmdlLoadFromMemWithMem failed, ret = " << acl_ret;
      return kLiteError;
    }
    infer_id_ = model_id_;
  } else {
    if (options_->is_bundle_model) {
      auto acl_ret = CALL_ASCEND_API(aclmdlBundleLoadFromMem, om_data, om_data_size, &model_id_);
      if (acl_ret != ACL_ERROR_NONE) {
        MS_LOG(ERROR) << "Call aclmdlLoadFromMem failed, ret = " << acl_ret;
        return kLiteError;
      }
      acl_ret = CALL_ASCEND_API(aclmdlBundleGetModelId, model_id_, 0, &infer_id_);
      if (acl_ret != ACL_ERROR_NONE) {
        MS_LOG(ERROR) << "Call aclmdlBundleGetModelId failed, ret = " << acl_ret << "!";
        return kLiteError;
      }
      acl_ret = CALL_ASCEND_API(aclmdlBundleGetModelId, model_id_, 1, &update_id_);
      if (acl_ret != ACL_ERROR_NONE) {
        MS_LOG(ERROR) << "Call aclmdlBundleGetModelId failed, ret = " << acl_ret << "!";
        return kLiteError;
      }
    } else {
      auto acl_ret = CALL_ASCEND_API(aclmdlLoadFromMem, om_data, om_data_size, &model_id_);
      if (acl_ret != ACL_ERROR_NONE) {
        MS_LOG(ERROR) << "Call aclmdlLoadFromMem failed, ret = " << acl_ret;
        return kLiteError;
      }
      infer_id_ = model_id_;
    }
  }
  // model init model resource
  if (!PreInitModelResource()) {
    (void)CALL_ASCEND_API(aclmdlUnload, model_id_);
    MS_LOG(ERROR) << "Pre init model resource failed.";
    return kLiteError;
  }
  loaded_ = true;
  MS_LOG(INFO) << "Load model model success.";
  return kSuccess;
}

Status ModelProcess::UnLoad() {
  if (!loaded_) {
    MS_LOG(INFO) << "Model has not been loaded or has been unloaded";
    return kSuccess;
  }
  loaded_ = false;
  aclError ret = ACL_ERROR_NONE;
  if (options_->is_bundle_model) {
    ret = CALL_ASCEND_API(aclmdlBundleUnload, model_id_);
  } else {
    ret = CALL_ASCEND_API(aclmdlUnload, model_id_);
  }
  if (ret != ACL_ERROR_NONE) {
    MS_LOG(ERROR) << "Unload model failed, ret = " << ret;
    return kLiteError;
  }
  if (model_desc_ != nullptr) {
    ret = CALL_ASCEND_API(aclmdlDestroyDesc, model_desc_);
    if (ret != ACL_ERROR_NONE) {
      MS_LOG(ERROR) << "Unload model failed, ret = " << ret;
      return kLiteError;
    }
    model_desc_ = nullptr;
  }
  DestroyInputsBuffer();
  DestroyOutputsBuffer();
  DestoryUpdateWeightBuffer();
  if (options_->share_workspace && weight_ptr_ != nullptr) {
    CALL_ASCEND_API(aclrtFree, weight_ptr_);
    weight_ptr_ = nullptr;
  }
  if (options_->share_weightspace && work_ptr_ != nullptr) {
    CALL_ASCEND_API(aclrtFree, work_ptr_);
    work_ptr_ = nullptr;
  }
  MS_LOG(INFO) << "End unload model " << model_id_;
  return kSuccess;
}

bool ModelProcess::IsDynamicShape() { return IsDynamicBatchSize() || IsDynamicImageSize() || IsDynamicDims(); }

bool ModelProcess::IsDynamicBatchSize() { return !dynamic_shape_options_.batch_size.empty(); }

bool ModelProcess::IsDynamicImageSize() { return !dynamic_shape_options_.image_size.empty(); }

bool ModelProcess::IsDynamicDims() { return dynamic_shape_options_.dynamic_dims.second != 0; }

Status ModelProcess::ResetInputSize(const std::vector<ShapeVector> &new_shapes) {
  for (size_t index = 0; index < new_shapes.size(); index++) {
    std::vector<int64_t> shape = new_shapes[index];
    size_t elem_count = 1;
    for (size_t i = 0; i < shape.size(); i++) {
      if (shape[i] < 0) {
        elem_count = 0;
        break;
      }
      elem_count *= shape[i];
    }
    input_infos_[index].dims = shape;
    auto data_type = CALL_ASCEND_API(aclmdlGetInputDataType, model_desc_, index);
    auto new_buffer_size = elem_count * CALL_ASCEND_API(aclDataTypeSize, data_type);
    if (!is_dynamic_input_) {
      input_infos_[index].buffer_size = new_buffer_size;
    } else if (new_buffer_size > input_infos_[index].buffer_size) {
      is_dynamic_resize_input_ = true;
      input_infos_[index].buffer_size = new_buffer_size;
    }
  }
  return kSuccess;
}

Status ModelProcess::ResetOutputSize() {
  if (model_desc_ == nullptr) {
    MS_LOG(ERROR) << " Model desc is nullptr.";
    return kLiteError;
  }
  aclDataType data_type;
  aclError ret;
  size_t output_size = CALL_ASCEND_API(aclmdlGetNumOutputs, model_desc_);
  for (size_t index = 0; index < output_size; index++) {
    struct aclmdlIODims dims;
    ret = CALL_ASCEND_API(aclmdlGetCurOutputDims, model_desc_, index, &dims);
    if (ret != ACL_ERROR_NONE) {
      MS_LOG(ERROR) << "get output dim error.";
      return kLiteError;
    }
    std::vector<int64_t> shape(dims.dims, dims.dims + dims.dimCount);
    size_t elem_count = 1;
    for (size_t i = 0; i < dims.dimCount; i++) {
      if (dims.dims[i] < 0) {
        elem_count = 0;
        break;
      }
      elem_count *= dims.dims[i];
    }
    data_type = CALL_ASCEND_API(aclmdlGetOutputDataType, model_desc_, index);
    output_infos_[index].dims = shape;
    output_infos_[index].buffer_size = elem_count * CALL_ASCEND_API(aclDataTypeSize, data_type);
  }
  return kSuccess;
}

Status ModelProcess::Resize(const std::vector<ShapeVector> &new_shapes) {
  if (!loaded_) {
    MS_LOG(ERROR) << "Model has not been loaded";
    return kLiteError;
  }
  auto input_shapes = GetInputShape();
  if (input_shapes.size() != new_shapes.size()) {
    MS_LOG(ERROR) << "Invalid new input size " << new_shapes.size() << ", expect input size " << input_shapes.size();
    return kLiteError;
  }
  bool input_shape_changed = false;
  for (size_t i = 0; i < new_shapes.size(); i++) {
    auto new_shape = new_shapes[i];
    if (std::any_of(new_shape.begin(), new_shape.end(), [](auto dim) { return dim < 0; })) {
      MS_LOG(ERROR) << "New shape of input " << i << " cannot be dynamic, new shape: " << new_shape;
      return kLiteError;
    }
    if (input_shapes[i] != new_shape) {
      input_shape_changed = true;
    }
  }
  if (!input_shape_changed) {
    return kSuccess;
  }
  if (is_dynamic_input_) {
    return ResizeDynamicInputShape(new_shapes);
  }
  if (is_dynamic_shape_range_) {
    return ResizeDynamicInputShapeRange(new_shapes);
  }
  if (!IsDynamicShape()) {
    MS_LOG(ERROR) << "Not support dynamic input";
    return kLiteError;
  }
  if (!ResizeDynamicBatchAndImageSize(new_shapes)) {
    MS_LOG(ERROR) << "Resize dynamic batch and image size failed";
    return kLiteError;
  }

  return kSuccess;
}

Status ModelProcess::ResizeDynamicInputShape(const std::vector<ShapeVector> &new_shapes) {
  MS_LOG(INFO) << "Start to resize dynamic input shape";
  // If it is not the first time to resize input shape, the old addr need to be free
  ResetInputSize(new_shapes);
  FreeResourceInput(input_infos_);
  if (is_dynamic_resize_input_) {
    inputs_ = CALL_ASCEND_API(aclmdlCreateDataset);
    if (inputs_ == nullptr) {
      MS_LOG(ERROR) << "Create input dataset failed";
      return kLiteError;
    }
  }
  for (size_t i = 0; i < new_shapes.size(); ++i) {
    if (is_dynamic_resize_input_) {
      void *data_buf = nullptr;
      if (!CreateDataBuffer(&data_buf, input_infos_[i].buffer_size, inputs_)) {
        MS_LOG(ERROR) << "Add input data buffer failed";
        return kLiteError;
      }
      auto data_type = CALL_ASCEND_API(aclmdlGetInputDataType, model_desc_, i);
      std::string input_name = CALL_ASCEND_API(aclmdlGetInputNameByIndex, model_desc_, i);
      if (input_name.empty()) {
        MS_LOG(ERROR) << "Get name of input " << i << " failed.";
        return kLiteError;
      }
      MS_LOG(INFO) << "Name of input " << i << " is " << input_name;
      input_infos_[i].cur_device_data = data_buf;
      input_infos_[i].device_data = data_buf;
      input_infos_[i].data_type = data_type;
      input_infos_[i].name = input_name;
      auto data_buffer = CALL_ASCEND_API(aclmdlGetDatasetBuffer, inputs_, i);
      input_infos_[i].dynamic_acl_data_buffer = data_buffer;
    }

    aclTensorDesc *input_desc =
      CALL_ASCEND_API(aclCreateTensorDesc, ACL_FLOAT, new_shapes[i].size(), &new_shapes[i][0], ACL_FORMAT_NCHW);
    auto ret = CALL_ASCEND_API(aclmdlSetDatasetTensorDesc, inputs_, input_desc, i);
    input_infos_[i].dynamic_acl_tensor_desc = input_desc;
    if (ret != ACL_ERROR_NONE) {
      MS_LOG(ERROR) << "Acl set dataset tensor desc failed";
      return kLiteError;
    }
  }
  is_dynamic_resize_input_ = false;
  MS_LOG(INFO) << "Resize dynamic input shape success";
  return kSuccess;
}

Status ModelProcess::ResizeDynamicInputShapeRange(const std::vector<ShapeVector> &new_shapes) {
  MS_LOG(INFO) << "Start to resize dynamic input shape range";
  for (size_t i = 0; i < new_shapes.size(); ++i) {
    std::vector<int64_t> shape = new_shapes[i];
    auto buffer_size = CALL_ASCEND_API(aclmdlGetInputSizeByIndex, model_desc_, i);
    auto data_type = CALL_ASCEND_API(aclmdlGetInputDataType, model_desc_, i);
    size_t elem_count = 1;
    for (size_t j = 0; j < shape.size(); ++j) {
      if (shape[j] < 0) {
        MS_LOG(ERROR) << "The resize shape has the dim less than 0";
        return kLiteError;
      }
      elem_count *= shape[j];
    }
    auto new_buffer_size = elem_count * CALL_ASCEND_API(aclDataTypeSize, data_type);
    if (new_buffer_size > buffer_size) {
      MS_LOG(ERROR) << "The resize shape is over shape range";
      return kLiteError;
    }
    input_infos_[i].dims = shape;
    aclTensorDesc *input_desc =
      CALL_ASCEND_API(aclCreateTensorDesc, ACL_FLOAT, new_shapes[i].size(), &new_shapes[i][0], ACL_FORMAT_NCHW);
    auto ret = CALL_ASCEND_API(aclmdlSetDatasetTensorDesc, inputs_, input_desc, i);
    (void)CALL_ASCEND_API(aclDestroyTensorDesc, input_desc);
    if (ret != ACL_ERROR_NONE) {
      MS_LOG(ERROR) << "Acl set dataset tensor desc failed";
      return kLiteError;
    }
  }
  MS_LOG(INFO) << "Resize dynamic input shape range success";
  return kSuccess;
}

Status ModelProcess::ResizeDynamicBatchAndImageSize(const std::vector<ShapeVector> &new_shapes) {
  if (model_desc_ == nullptr || inputs_ == nullptr) {
    MS_LOG(ERROR) << "Model is not inited";
    return kLiteError;
  }
  size_t index;
  auto ret = CALL_ASCEND_API(aclmdlGetInputIndexByName, model_desc_, ACL_DYNAMIC_TENSOR_NAME, &index);
  if (ret != ACL_ERROR_NONE) {
    MS_LOG(ERROR) << "Get index of dynamic tensor failed";
    return kLiteError;
  }
  if (IsDynamicBatchSize()) {
    int32_t batch_size = 0;
    if (!dyn_shape_proc_.CheckAndGetBatchSize(new_shapes, &batch_size)) {
      MS_LOG(ERROR) << "Failed to check batch size";
      return kLiteError;
    }
    MS_LOG(INFO) << "Set Batch size(" << batch_size << ") of input " << index << ".";
    ret = CALL_ASCEND_API(aclmdlSetDynamicBatchSize, infer_id_, inputs_, index, batch_size);
    if (ret != ACL_ERROR_NONE) {
      MS_LOG(ERROR) << "Set dynamic batch size failed, model_id is " << infer_id_;
      return kLiteError;
    }
  } else if (IsDynamicImageSize()) {
    int32_t height = 0;
    int32_t width = 0;
    if (!dyn_shape_proc_.CheckAndGetImageSize(new_shapes, &height, &width)) {
      MS_LOG(ERROR) << "Failed to check image size";
      return kLiteError;
    }
    MS_LOG(INFO) << "Set Image size(" << height << "," << width << ") of input " << index << ".";
    ret = CALL_ASCEND_API(aclmdlSetDynamicHWSize, infer_id_, inputs_, index, height, width);
    if (ret != ACL_ERROR_NONE) {
      MS_LOG(ERROR) << "Set dynamic batch size failed, model_id is " << infer_id_;
      return kLiteError;
    }
  } else if (IsDynamicDims()) {
    aclmdlIODims dynamic_dims;
    if (!dyn_shape_proc_.CheckAndGetDynamicDims(new_shapes, &dynamic_dims)) {
      MS_LOG(ERROR) << "CheckAndGetDynamicDims failed.";
      return kLiteError;
    }
    ret = aclmdlSetInputDynamicDims(infer_id_, inputs_, index, &dynamic_dims);
    if (ret != ACL_ERROR_NONE) {
      MS_LOG(ERROR) << "aclmdlSetInputDynamicDims failed.";
      return kLiteError;
    }
  } else {
    MS_LOG(ERROR) << "Not support dynamic input";
    return kLiteError;
  }
  if (!ResetInputSize(new_shapes)) {
    MS_LOG(ERROR) << "Reset input size failed";
    return kLiteError;
  }
  if (!ResetOutputSize()) {
    MS_LOG(ERROR) << "Reset output size failed";
    return kLiteError;
  }
  return kSuccess;
}

void ModelProcess::DestroyInputsDataset() {
  if (inputs_ == nullptr) {
    return;
  }
  for (size_t i = 0; i < CALL_ASCEND_API(aclmdlGetDatasetNumBuffers, inputs_); i++) {
    auto dataBuffer = CALL_ASCEND_API(aclmdlGetDatasetBuffer, inputs_, i);
    CALL_ASCEND_API(aclDestroyDataBuffer, dataBuffer);
  }
  CALL_ASCEND_API(aclmdlDestroyDataset, inputs_);
  inputs_ = nullptr;
}

void ModelProcess::UpdateBufferSize(const std::vector<mindspore::MSTensor> &inputs) {
  if (IsDynamicShape()) {
    for (size_t i = 0; i < inputs.size(); i++) {
      input_infos_[i].buffer_size = inputs[i].DataSize();
    }
  }
}
Status ModelProcess::CheckAndInitInput(const std::vector<mindspore::MSTensor> &inputs) {
  aclError ret;
  inputs_ = CALL_ASCEND_API(aclmdlCreateDataset);
  // check inputs
  // if (CheckTensorByTensorInfo(inputs, input_infos_) != lite::RET_OK) {
  //   MS_LOG(ERROR) << "Check input tensor failed.";
  //   return lite::RET_ERROR;
  // }
  UpdateBufferSize(inputs);
  // copy inputs
  for (size_t i = 0; i < input_infos_.size(); ++i) {
    auto &info = input_infos_[i];
    auto input = inputs[i];
    void *data = input.MutableData();
    void *input_buffer = nullptr;
    if (!is_run_on_device_) {
      info.cur_device_data = info.device_data;
      ret = CALL_ASCEND_API(aclrtMemcpy, info.cur_device_data, info.buffer_size, data, input.DataSize(),
                            ACL_MEMCPY_HOST_TO_DEVICE);
      if (ret != ACL_ERROR_NONE) {
        MS_LOG(ERROR) << "Acl memcpy input " << i << " data to device failed, src input size: " << input.DataSize()
                      << ", dst device buffer size: " << info.buffer_size;
        return kLiteError;
      }
      input_buffer = info.cur_device_data;
    } else {
      input_buffer = data;
    }
    auto data_buffer = CALL_ASCEND_API(aclCreateDataBuffer, input_buffer, info.buffer_size);
    if (data_buffer == nullptr) {
      MS_LOG(ERROR) << "Create Data Buffer failed";
      return kLiteError;
    }
    ret = CALL_ASCEND_API(aclmdlAddDatasetBuffer, inputs_, data_buffer);
    if (ret != ACL_ERROR_NONE) {
      MS_LOG(ERROR) << "Add data buffer failed";
      CALL_ASCEND_API(aclDestroyDataBuffer, data_buffer);
      return kLiteError;
    }
  }
  if (ProcDynamicShape(inputs) != kSuccess) {
    MS_LOG(ERROR) << "Proc input dynamic shape failed.";
    return kLiteError;
  }
  return kSuccess;
}

Status ModelProcess::ProcDynamicShape(const std::vector<mindspore::MSTensor> &inputs) {
  if (!IsDynamicShape()) {
    MS_LOG(DEBUG) << "Input is not dynamic shape";
    return kSuccess;
  }
  if (IsDynamicBatchSize()) {
    if (SetBatchSize(inputs) != kSuccess) {
      MS_LOG(ERROR) << "Set dynamic batch size failed.";
      return kLiteError;
    }
  }
  if (IsDynamicImageSize()) {
    if (SetImageSize(inputs) != kSuccess) {
      MS_LOG(ERROR) << "Set dynamic image size failed.";
      return kLiteError;
    }
  }
  if (ResetOutputSize() != kSuccess) {
    MS_LOG(ERROR) << "Reset output size failed";
    return kLiteError;
  }
  return kSuccess;
}

Status ModelProcess::SetBatchSize(const std::vector<mindspore::MSTensor> &inputs) {
  auto batch_size_tensor = inputs[inputs.size() - 1];
  size_t data_type_size = lite::DataTypeSize(static_cast<enum TypeId>(batch_size_tensor.DataType()));
  size_t num = 0;
  if (data_type_size != 0) {
    num = batch_size_tensor.DataSize() / data_type_size;
  }
  if (num != kBatchSizeNum) {
    MS_LOG(ERROR) << "Batch size num should be " << kBatchSizeNum;
    return kLiteError;
  }
  auto *ptr = reinterpret_cast<const int32_t *>(batch_size_tensor.Data().get());
  // CHECK_NULL_RETURN(ptr);
  auto batch_size = ptr[0];
  aclError ret;
  size_t index;
  ret = CALL_ASCEND_API(aclmdlGetInputIndexByName, model_desc_, ACL_DYNAMIC_TENSOR_NAME, &index);
  if (ret != ACL_ERROR_NONE) {
    MS_LOG(ERROR) << "Get index failed";
    return kLiteError;
  }
  MS_LOG(INFO) << "Set Batch size(" << batch_size << ") of input " << index << ".";
  ret = CALL_ASCEND_API(aclmdlSetDynamicBatchSize, model_id_, inputs_, index, batch_size);
  if (ret != ACL_ERROR_NONE) {
    MS_LOG(ERROR) << "Set dynamic batch size failed, model_id is " << model_id_;
    return kLiteError;
  }
  return kSuccess;
}

Status ModelProcess::SetImageSize(const std::vector<mindspore::MSTensor> &inputs) {
  auto image_size_tensor = inputs[inputs.size() - 1];
  size_t data_type_size = lite::DataTypeSize(static_cast<enum TypeId>(image_size_tensor.DataType()));
  size_t num = 0;
  if (data_type_size != 0) {
    num = image_size_tensor.DataSize() / data_type_size;
  }
  if (num != kImageSizeHwNum) {
    MS_LOG(ERROR) << "Image size hw num should be " << kImageSizeHwNum;
    return kLiteError;
  }
  auto *hw = reinterpret_cast<const int32_t *>(image_size_tensor.Data().get());
  // CHECK_NULL_RETURN(hw);
  int32_t height = hw[0];
  int32_t width = hw[1];
  size_t index;
  aclError ret = ACL_ERROR_NONE;
  ret = CALL_ASCEND_API(aclmdlGetInputIndexByName, model_desc_, ACL_DYNAMIC_TENSOR_NAME, &index);
  if (ret != ACL_ERROR_NONE) {
    MS_LOG(ERROR) << "Get index failed";
    return kLiteError;
  }
  MS_LOG(INFO) << "Set Image size(" << height << "," << width << ") of input " << index << ".";
  ret = aclmdlSetDynamicHWSize(model_id_, inputs_, index, height, width);
  if (ret != ACL_ERROR_NONE) {
    MS_LOG(ERROR) << "Set dynamic batch size failed, model_id is " << model_id_;
    return kLiteError;
  }
  return kSuccess;
}

Status ModelProcess::PredictFromHost(const std::vector<mindspore::MSTensor> &inputs,
                                   std::vector<mindspore::MSTensor> *outputs) {
  // if (SortTensorInfoByName(inputs, &input_infos_) != lite::RET_OK) {
  //   MS_LOG(ERROR) << "Sort input tensor info failed.";
  //   return lite::RET_ERROR;
  // }
  MS_LOG(WARNING) << "output_infos_ size: " << output_infos_.size();
  Status ret = CheckAndInitInput(inputs);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "CheckAndInitInput failed.";
    return kLiteError;
  }

  auto env = std::getenv("GLOG_v");
  if (env != nullptr && env[0] == '1') {
    struct timeval start_time;
    struct timeval end_time;
    (void)gettimeofday(&start_time, nullptr);
    if (is_sharing_workspace_) {
      MS_LOG(DEBUG) << "Need to lock before aclmdlExecute.";
      AclMemManager::GetInstance().Lock();
    }
    CALL_ASCEND_API(aclmdlExecute, model_id_, inputs_, outputs_);
    if (is_sharing_workspace_) {
      MS_LOG(DEBUG) << "Need to unlock after aclmdlExecute.";
      AclMemManager::GetInstance().Unlock();
    }
    (void)gettimeofday(&end_time, nullptr);
    constexpr uint64_t kUSecondInSecond = 1000000;
    uint64_t cost =
      (kUSecondInSecond * static_cast<uint64_t>(end_time.tv_sec) + static_cast<uint64_t>(end_time.tv_usec)) -
      (kUSecondInSecond * static_cast<uint64_t>(start_time.tv_sec) + static_cast<uint64_t>(start_time.tv_usec));
    MS_LOG(WARNING) << "Model execute in " << cost << " us";
  } else {
    if (is_sharing_workspace_) {
      MS_LOG(DEBUG) << "Need to lock before aclmdlExecute.";
      AclMemManager::GetInstance().Lock();
    }
    CALL_ASCEND_API(aclmdlExecute, model_id_, inputs_, outputs_);
    if (is_sharing_workspace_) {
      MS_LOG(DEBUG) << "Need to unlock after aclmdlExecute.";
      AclMemManager::GetInstance().Unlock();
    }
    MS_LOG(WARNING) << "Model execute success. ";
  }

  // DestroyInputsDataset();
  // if (acl_ret != ACL_ERROR_NONE) {
  //   MS_LOG(ERROR) << "Execute Model Failed, ret = " << acl_ret;
  //   return lite::RET_ERROR;
  // }
  auto status = GetOutputs(outputs);
  if (status != kSuccess) {
    MS_LOG(ERROR) << "Build outputs failed";
    return status;
  }

  MS_LOG(WARNING) << "Execute model success";
  return kSuccess;
}

void ModelProcess::DestoryUpdateWeightBuffer() {
  if (is_run_on_device_) {
    for (const auto &item : weight_input_infos_) {
      if (item.device_data != nullptr) {
        CALL_ASCEND_API(aclrtFreeHost, item.device_data);
      }
    }
  } else {
    for (const auto &item : weight_input_infos_) {
      if (item.device_data != nullptr) {
        CALL_ASCEND_API(aclrtFree, item.device_data);
      }
    }
  }
  weight_input_infos_.clear();
  if (weight_inputs_ != nullptr) {
    for (size_t i = 0; i < CALL_ASCEND_API(aclmdlGetDatasetNumBuffers, weight_inputs_); ++i) {
      aclDataBuffer *dataBuffer = CALL_ASCEND_API(aclmdlGetDatasetBuffer, weight_inputs_, i);
      (void)CALL_ASCEND_API(aclDestroyDataBuffer, dataBuffer);
    }
    (void)CALL_ASCEND_API(aclmdlDestroyDataset, weight_inputs_);
    weight_inputs_ = nullptr;
  }
  if (weight_outputs_ != nullptr) {
    MS_CHECK_TRUE_RET_VOID(weight_outputs_ != nullptr);
    (void)CALL_ASCEND_API(aclmdlDestroyDataset, weight_outputs_);
    weight_outputs_ = nullptr;
  }
  inited_weights_ = false;
  MS_LOG(INFO) << "Destroy weight input success.";
}

void ModelProcess::FreeResourceInput(std::vector<AclTensorInfo> acl_tensor_info) {
  for (const auto &item : acl_tensor_info) {
    if (item.dynamic_acl_tensor_desc != nullptr) {
      CALL_ASCEND_API(aclDestroyTensorDesc, item.dynamic_acl_tensor_desc);
    }
    if (is_dynamic_resize_input_) {
      if (item.device_data != nullptr) {
        if (!is_run_on_device_) {
          CALL_ASCEND_API(aclrtFree, item.device_data);
        } else {
          CALL_ASCEND_API(aclrtFreeHost, item.device_data);
        }
      }
      if (item.dynamic_acl_data_buffer != nullptr) {
        CALL_ASCEND_API(aclDestroyDataBuffer, item.dynamic_acl_data_buffer);
      }
    }
  }
  if (is_dynamic_resize_input_) {
    CALL_ASCEND_API(aclmdlDestroyDataset, inputs_);
    inputs_ = nullptr;
  }
}

static Status ConstructTensorDesc(const std::vector<AclTensorInfo> &acl_tensor_list, std::vector<std::string> *names,
                                  std::vector<std::vector<int64_t>> *shapes, std::vector<enum DataType> *data_types,
                                  std::vector<size_t> *mem_sizes) {
  names->clear();
  shapes->clear();
  data_types->clear();
  mem_sizes->clear();
  for (size_t i = 0; i < acl_tensor_list.size(); ++i) {
    const auto &info = acl_tensor_list[i];
    names->emplace_back(info.name);
    shapes->emplace_back(info.dims);
    data_types->emplace_back(static_cast<DataType>(TransToDataType(info.data_type)));
    mem_sizes->emplace_back(info.buffer_size);
  }

  if (names->size() != acl_tensor_list.size() || shapes->size() != acl_tensor_list.size() ||
      data_types->size() != acl_tensor_list.size() || mem_sizes->size() != acl_tensor_list.size()) {
    MS_LOG(ERROR) << "Inner error, size do not match: names size " << names->size() << " shapes size " << shapes->size()
                  << " data types size " << data_types->size() << " mem sizes size " << mem_sizes->size()
                  << " acl_tensor_list size " << acl_tensor_list.size();
    return kLiteError;
  }

  return kSuccess;
}

Status ModelProcess::ConstructTensor(std::vector<mindspore::MSTensor> *outputs) {
  if (outputs == nullptr) {
    MS_LOG(ERROR) << "Ms tensor output is nullptr.";
    return kLiteError;
  }
  // if (outputs->size() != output_infos_.size()) {
  //   MS_LOG(ERROR) << "Actual tensor count not match, required count " << output_infos_.size() << ", given count "
  //                 << outputs->size();
  //   return lite::RET_ERROR;
  // }
  std::vector<std::string> names;
  std::vector<std::vector<int64_t>> shapes;
  std::vector<enum DataType> data_types;
  std::vector<size_t> mem_sizes;
  if (ConstructTensorDesc(output_infos_, &names, &shapes, &data_types, &mem_sizes) != kSuccess) {
    MS_LOG(ERROR) << "Construct tensor desc failed.";
    return kLiteError;
  }
  for (size_t i = 0; i < output_infos_.size(); i++) {
    MS_LOG(WARNING) << "out tensor info: " << output_infos_[i].name;

    // const std::string &name, enum DataType type, const std::vector<int64_t> &shape,
    //  const void *data, size_t data_len, const std::string &device, int device_id
    auto tensor = MSTensor::CreateTensor(names[i], data_types[i], shapes[i], nullptr, 0);
    if (tensor == nullptr) {
      MS_LOG(ERROR) << "create tensor failed.";
      return kLiteError;
    }
    outputs->push_back(*tensor);
  }

  // set output info and malloc data size
  for (size_t i = 0; i < output_infos_.size(); ++i) {
    std::string lite_output_name = (*outputs)[i].Name();
    if (lite_output_name != names[i]) {
      MS_LOG(DEBUG) << "Lite output name: " << lite_output_name;
    }
    (*outputs)[i].SetFormat(Format::NCHW);
    (*outputs)[i].SetDataType(data_types[i]);
    (*outputs)[i].SetShape(shapes[i]);
    (*outputs)[i].MutableData();
    if ((*outputs)[i].DataSize() != mem_sizes[i]) {
      MS_LOG(ERROR) << "Ms tensor size " << (*outputs)[i].DataSize() << " not match acl tensor size " << mem_sizes[i];
      return kLiteError;
    }
  }
  aclrtMemcpyKind kind = is_run_on_device_ ? ACL_MEMCPY_HOST_TO_HOST : ACL_MEMCPY_DEVICE_TO_HOST;
  for (size_t i = 0; i < output_infos_.size(); ++i) {
    if (output_infos_[i].cur_device_data == nullptr) {
      // when run on device, cur_device_data is nullptr before first execute
      continue;
    }
    auto ret = CALL_ASCEND_API(aclrtMemcpy, (*outputs)[i].MutableData(), (*outputs)[i].DataSize(),
                               output_infos_[i].cur_device_data, output_infos_[i].buffer_size, kind);
    if (ret != ACL_ERROR_NONE) {
      MS_LOG(ERROR) << "Memcpy input " << i << " from " << (is_run_on_device_ ? "host" : "device")
                    << " to host failed, memory size " << output_infos_[i].buffer_size;
      return kLiteError;
    }
    MS_LOG(ERROR) << "output data size: " << output_infos_[i].buffer_size << ", "
                  << static_cast<float *>((*outputs)[i].MutableData())[0] << ", "
                  << static_cast<float *>((*outputs)[i].MutableData())[1];
  }
  return kSuccess;
}

Status ModelProcess::GetOutputs(std::vector<mindspore::MSTensor> *outputs) {
  if (outputs == nullptr) {
    MS_LOG(ERROR) << "Ms tensor output is nullptr.";
    return kLiteError;
  }

  if (ConstructTensor(outputs) != kSuccess) {
    MS_LOG(ERROR) << "Construct ms tensor failed.";
    return kLiteError;
  }
  return kSuccess;
}

}  // namespace mindspore
