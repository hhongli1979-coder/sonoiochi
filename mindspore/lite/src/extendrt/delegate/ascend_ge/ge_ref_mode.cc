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

#include "extendrt/delegate/ascend_ge/ge_ref_mode.h"
#include <cstddef>
#include <utility>
#include <map>
#include <memory>
#include <algorithm>
#include "extendrt/delegate/ascend_ge/ge_session_manager.h"
#include "extendrt/delegate/ascend_ge/ge_utils.h"
#include "extendrt/delegate/ascend_ge/ge_dynamic_utils.h"
#include "src/common/log_util.h"
#include "src/common/utils.h"
#include "src/extendrt/utils/func_graph_utils.h"
#include "mindspore/ops/op_def/nn_ops.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_p.h"
#include "mindspore/ccsrc/plugin/res_manager/ascend/op_adapter/transform_util.h"
#include "acl/acl_base.h"

namespace mindspore {
namespace {
constexpr size_t kAlignRefData = 32;
const size_t kMemAlignSize = 512;
constexpr int64_t kShapeDimAny = -1;

size_t ALIGN_UP_REF_DATA(size_t size) {
  return ((size + kMemAlignSize + kAlignRefData - 1) / kMemAlignSize) * kMemAlignSize;
}
}  // namespace

DynKVCacheInfo dyn_kv_cache_info_;
std::vector<RefDataInfo> ref_data_infos_;
std::vector<InOutBufferInfo> inputs_buffer_infos_;
std::vector<InOutBufferInfo> outputs_buffer_infos_;
std::shared_ptr<GeMemoryManager> memory_manager_ = nullptr;
std::shared_ptr<GeContextManager> context_manager_ = nullptr;

void SetRefShape(std::vector<int64_t> *ref_shape, bool dyn, std::string tensor_name) {
  MS_CHECK_TRUE_RET_VOID(ref_shape != nullptr);
  if (!dyn_kv_cache_info_.dynamic_kv_cache) {
    return;
  }
  size_t b_index = kDim0;
  size_t s_index = kDim2;
  if (dyn_kv_cache_info_.kv_cache_layout == lite::kKVCacheLayoutBSH) {
    s_index = kDim1;
  }
  if (dyn) {
    if (dyn_kv_cache_info_.batch_size_dyn) {
      (*ref_shape)[b_index] = kShapeDimAny;
      MS_LOG(INFO) << "For " << tensor_name << " update batch size to dyn(-1) for ge_option.";
    }
    if (dyn_kv_cache_info_.seq_length_dyn) {
      (*ref_shape)[s_index] = kShapeDimAny;
      MS_LOG(INFO) << "For " << tensor_name << " update seq length size to dyn(-1) for ge_option.";
    }
  } else {
    if (dyn_kv_cache_info_.batch_size_dyn) {
      (*ref_shape)[b_index] = dyn_kv_cache_info_.real_batch_size;
      MS_LOG(INFO) << "For " << tensor_name << " update batch size to " << dyn_kv_cache_info_.real_batch_size
                   << " for ge_option.";
    }
    if (dyn_kv_cache_info_.seq_length_dyn) {
      (*ref_shape)[s_index] = dyn_kv_cache_info_.real_seq_len_size;
      MS_LOG(INFO) << "For " << tensor_name << " update seq length size to " << dyn_kv_cache_info_.real_seq_len_size
                   << " for ge_option.";
    }
  }
}

bool SetDynamicKVCache(const FuncGraphPtr &func_graph) {
  auto graph_inputs = func_graph->get_inputs();
  auto has_dynamic_input = std::any_of(graph_inputs.begin(), graph_inputs.end(), [](const AnfNodePtr &input) {
    auto shape = FuncGraphUtils::GetTensorShape({input, 0});
    return std::any_of(shape.begin(), shape.end(), [](auto dim) { return dim < 0; });
  });
  if (!has_dynamic_input) {
    MS_LOG(INFO) << "Not detect dynamic input in graph";
    return true;
  }
  auto nodes = func_graph->TopoSort(func_graph->get_return());
  if (nodes.empty()) {
    MS_LOG(WARNING) << "There are no nodes in the graph";
    return true;
  }
  constexpr size_t kv_index = 2;  // primitive, kv cache, kv
  for (auto &node : nodes) {
    auto cnode = node->cast<CNodePtr>();
    if (!cnode || !IsPrimitiveCNode(cnode, prim::kPrimPromptKVCache)) {
      continue;
    }
    auto inputs = cnode->inputs();
    if (inputs.size() <= kv_index) {
      MS_LOG(WARNING) << "PrimPromptKVCache " << cnode->fullname_with_scope() << " input size " << inputs.size() - 1
                      << " <= kv index " << kv_index - 1;
      continue;
    }
    auto kv_input = inputs[kv_index];
    if (kv_input == nullptr) {
      MS_LOG(WARNING) << "PrimPromptKVCache " << cnode->fullname_with_scope() << " kv input is nullptr";
      continue;
    }
    if (!IsPrimitiveCNode(kv_input, prim::kPrimPadV3)) {
      dyn_kv_cache_info_.dynamic_kv_cache = true;
      dyn_kv_cache_info_.seq_length_dyn = true;
      auto kv_shape = FuncGraphUtils::GetTensorShape({kv_input, 0});
      if (kv_shape.size() == kShape4dDims) {
        dyn_kv_cache_info_.kv_cache_layout = lite::kKVCacheLayoutBNSD;
      } else if (kv_shape.size() == kShape3dDims) {
        dyn_kv_cache_info_.kv_cache_layout = lite::kKVCacheLayoutBSH;
      } else {
        MS_LOG(ERROR) << "Expect RefData shape to be BNSD or BSH when dynamic kv cache is enable, but got " << kv_shape;
        return false;
      }
    }
    break;
  }
  MS_LOG(INFO) << "Set dyn kv info dynamic_kv_cache : " << dyn_kv_cache_info_.dynamic_kv_cache;
  MS_LOG(INFO) << "Set dyn kv info seq_length_dyn : " << dyn_kv_cache_info_.seq_length_dyn;
  return true;
}

bool CheckRefDataInfo() {
  if (!dyn_kv_cache_info_.dynamic_kv_cache) {
    return true;
  }
  auto &ref_shape = ref_data_infos_.front().shape;
  for (size_t i = 0; i < ref_data_infos_.size(); i++) {
    auto &ref_data_info = ref_data_infos_[i];
    auto &para_name = ref_data_info.name;
    if (dyn_kv_cache_info_.kv_cache_layout == lite::kKVCacheLayoutBSH) {
      if (ref_data_info.shape.size() != kShape3dDims) {
        MS_LOG(ERROR) << "KVCache shape size is not " << kShape3dDims << ", while KVCache layout is "
                      << dyn_kv_cache_info_.kv_cache_layout << ", KVCache param " << para_name << ", shape "
                      << ref_data_info.shape;
        return false;
      }
    } else if (dyn_kv_cache_info_.kv_cache_layout == lite::kKVCacheLayoutBNSD) {
      if (ref_data_info.shape.size() != kShape4dDims) {
        MS_LOG(ERROR) << "KVCache shape size is not " << kShape4dDims << ", while KVCache layout is "
                      << dyn_kv_cache_info_.kv_cache_layout << ", KVCache param " << para_name << ", shape "
                      << ref_data_info.shape;
        return false;
      }
    } else {
      MS_LOG(ERROR) << "Unsupported KVCache layout " << dyn_kv_cache_info_.kv_cache_layout;
      return false;
    }
    if (ref_shape != ref_data_info.shape) {
      MS_LOG(ERROR) << "KVCache shape " << ref_data_info.shape << " of " << para_name << " != KVCache shape "
                    << ref_shape << " of " << ref_data_infos_.front().name;
      return false;
    }
  }
  return true;
}

bool InitRefDataList(const std::vector<std::pair<std::string, tensor::TensorPtr>> &ref_data_tensors) {
  for (auto &item : ref_data_tensors) {
    auto para_name = item.first;
    auto &tensor = item.second;
    RefDataInfo ref_data_info;
    ref_data_info.name = para_name;
    ref_data_info.shape = tensor->shape_c();
    ref_data_info.dtype = tensor->data_type();
    ref_data_info.host_data = item.second;
    MS_LOG(INFO) << "Init ref data info[" << ref_data_infos_.size() << "] :" << ref_data_info.name
                 << ", dtype:" << ref_data_info.dtype << ", shape:" << ref_data_info.shape;
    ref_data_infos_.push_back(ref_data_info);
  }
  return true;
}

bool InitRefDataDeviceTensor(int64_t session_id) {
  MS_LOG(INFO) << "InitRefDataDeviceTensor start.";
  if (ref_data_infos_.empty()) {
    MS_LOG(INFO) << "There is not ref data, no need to init ref data device data";
    return true;
  }
  std::map<std::string, RefDataInfo> session_ref_data_map;
  auto session_context = GeSessionManager::GetGeSessionContext(session_id);
  if (session_context != nullptr) {
    session_ref_data_map = session_context->ref_data_map_;
  }

  size_t ref_data_total_size = 0;
  std::map<std::string, tensor::TensorPtr> new_param_tensor_map;
  for (size_t i = 0; i < ref_data_infos_.size(); i++) {
    auto &item = ref_data_infos_[i];
    auto tensor = item.host_data;
    item.size = tensor->Size();
    item.host_data = nullptr;  // release host memory
    ShapeVector ref_data_shape = tensor->shape_c();
    SetRefShape(&ref_data_shape, true, item.name);
    auto desc = device::ascend::TransformUtil::GetGeTensorDesc(ref_data_shape, tensor->data_type(), kOpFormat_NCHW);
    if (desc == nullptr) {
      MS_LOG(ERROR) << "Failed to get Tensor Desc";
      return false;
    }
    desc->SetPlacement(::ge::kPlacementDevice);
    auto ret = item.ge_tensor.SetTensorDesc(*desc);
    if (ret != ACL_ERROR_NONE) {
      MS_LOG(ERROR) << "Failed to call ge::Tensor::SetTensorDesc, ret " << ret;
      return false;
    }
    if (auto ref_it = session_ref_data_map.find(item.name); ref_it != session_ref_data_map.end()) {
      auto &org_item = ref_it->second;
      MS_LOG(INFO) << "Find RefData " << item.name << ", shape " << org_item.shape << ", size " << org_item.size;
      if (org_item.size != item.size) {
        MS_LOG(ERROR) << "RefData " << item.name << " data size != the size in pre graph, current shape " << item.shape
                      << ", size " << item.size << ", pre shape " << org_item.shape << ", pre size " << org_item.size;
        return false;
      }
      auto dst_addr = ref_it->second.ge_tensor.GetData();
      ret = item.ge_tensor.SetData(dst_addr, item.size, [](uint8_t *) -> void {});
      if (ret != ge::GRAPH_SUCCESS) {
        MS_LOG(ERROR) << "Failed to call ge::Tensor SetData(uint8_t*, size, DeleteFunc), data size " << item.size;
        return false;
      }
    } else {
      item.offset = ref_data_total_size;
      ref_data_total_size += ALIGN_UP_REF_DATA(tensor->Size());
      new_param_tensor_map[item.name] = tensor;
    }
  }
  if (ref_data_total_size != 0) {
    auto device_memory = memory_manager_->MallocDeviceMemory("RefData input", ref_data_total_size);
    if (device_memory == nullptr) {
      return false;
    }
    for (auto &item : ref_data_infos_) {
      auto it = new_param_tensor_map.find(item.name);
      if (it == new_param_tensor_map.end()) {
        continue;
      }
      auto &tensor_val = it->second;
      auto dst_addr = device_memory + item.offset;
      if (!memory_manager_->MemcpyHost2Device(dst_addr, item.size, tensor_val->data_c(), tensor_val->Size())) {
        MS_LOG(ERROR) << "Failed to memory copy host data to device";
        return false;
      }
      auto ret = item.ge_tensor.SetData(dst_addr, item.size, [](uint8_t *) -> void {});
      if (ret != ge::GRAPH_SUCCESS) {
        MS_LOG(ERROR) << "Failed to call ge::Tensor SetData(uint8_t*, size, DeleteFunc), data size " << item.size;
        return false;
      }
      if (session_context != nullptr) {
        session_context->ref_data_map_[item.name] = item;
      }
    }
  }
  return true;
}

bool InitRefDataContext(const FuncGraphPtr &func_graph,
                        const std::vector<std::pair<std::string, tensor::TensorPtr>> &ref_data_tensors,
                        std::map<std::string, std::string> *ge_options_ptr,
                        const std::shared_ptr<mindspore::Context> &context, ConfigInfos config_infos) {
  if (!UpdateInputShapeOption(func_graph, ref_data_tensors, ge_options_ptr, context, config_infos)) {
    MS_LOG(ERROR) << "Failed to update input shape option";
    return false;
  }
  if (!InitRefDataList(ref_data_tensors)) {
    MS_LOG(ERROR) << "Failed to init ref data list";
    return false;
  }
  if (!InitMaxShapeParam(config_infos)) {
    MS_LOG(ERROR) << "Failed to init max shape size";
    return false;
  }
  return true;
}

bool BuildGraphRefMode(const FuncGraphPtr &anf_graph, uint32_t graph_id, const std::shared_ptr<ge::Session> &ge_session,
                       int64_t session_id, uint32_t device_id) {
  MS_LOG(INFO) << "Call GE CompileGraph start, graph id " << graph_id;
  ge::Status ret = ge_session->CompileGraph(graph_id);
  if (ret != ge::GRAPH_SUCCESS) {
    MS_LOG(ERROR) << "Call GE CompileGraph Failed: " << ge::GEGetErrorMsg();
    return false;
  }
  MS_LOG(INFO) << "Call GE CompileGraph end, graph id " << graph_id;
  if (!InitMemoryContextManager(session_id, device_id)) {
    return false;
  }

  if (!InitRefDataDeviceTensor(session_id)) {
    MS_LOG(ERROR) << "Failed to init ref data device data";
    return false;
  }

  // ref data input memories have been allocated
  // for input data memory
  if (!InitInputDeviceTensor(anf_graph)) {
    MS_LOG(ERROR) << "Failed to init input data device data";
    return false;
  }

  // for output memory
  if (!InitOutputDeviceTensor(anf_graph, graph_id, ge_session)) {
    MS_LOG(ERROR) << "Failed to init input data device data";
    return false;
  }
  return true;
}

bool RunGraphRefMode(uint32_t graph_id, const std::vector<tensor::Tensor> &inputs, std::vector<tensor::Tensor> *outputs,
                     const std::shared_ptr<ge::Session> &ge_session) {
  MS_LOG(INFO) << "RunGraphRefMode begin";
  std::vector<::ge::Tensor> ge_inputs;
  std::vector<::ge::Tensor> ge_outputs;
  if (!InitRealShapeParam(inputs)) {
    return false;
  }
  if (!InitInputDataTensor(inputs, &ge_inputs, &ge_outputs)) {
    MS_LOG(ERROR) << "Init input tensor failed in run graph.";
    return false;
  }
  auto stream = context_manager_->GetDefaultStream();
  if (!RunGraphWithStreamAsync(graph_id, stream, ge_inputs, &ge_outputs, ge_session)) {
    MS_LOG(ERROR) << "Failed in run graph with stream async.";
    return false;
  }
  if (!SyncDeviceOutputsToHost(outputs, &ge_outputs)) {
    MS_LOG(ERROR) << "Failed in sync device output to host.";
    return false;
  }
  MS_LOG(INFO) << "RunGraphRefMode end";
  return true;
}

bool InitMaxShapeParam(const ConfigInfos &config_infos) {
  if (ref_data_infos_.empty()) {
    MS_LOG(INFO) << "RefData count is empty";
    return true;
  }
  if (!CheckRefDataInfo()) {
    return false;
  }
  auto &ref_shape = ref_data_infos_.front().shape;
  size_t b_index = kDim0;
  size_t s_index = kDim2;
  if (ref_shape.size() == kShape3dDims) {  // BSH
    s_index = kDim1;
  } else if (ref_shape.size() == kShape4dDims) {  // BNSD
    s_index = kDim2;
  } else {
    MS_LOG(WARNING) << "RefData dim count is unexpected, shape " << ref_shape << ", name "
                    << ref_data_infos_.front().name;
    return true;
  }
  std::string max_batch_size;
  if (GetConfigOption("ascend_context", "max_batch_size", &max_batch_size, config_infos)) {
    MS_LOG(INFO) << "Get max batch size from config file, ascend_context, max_batch_size";
    dyn_kv_cache_info_.max_batch_size = std::stoi(max_batch_size);
  } else {
    MS_LOG(INFO) << "Get max batch size from ref data shape : " << ref_shape;
    dyn_kv_cache_info_.max_batch_size = ref_shape[b_index];
  }

  std::string max_seq_length;
  if (GetConfigOption("ascend_context", "max_seq_length", &max_seq_length, config_infos)) {
    MS_LOG(INFO) << "Get max seq length from config file, ascend_context, max_seq_length";
    dyn_kv_cache_info_.max_seq_len_size = std::stoi(max_seq_length);
  } else {
    MS_LOG(INFO) << "Get max seq length from ref data shape : " << ref_shape;
    dyn_kv_cache_info_.max_seq_len_size = ref_shape[s_index];
  }

  MS_LOG(INFO) << "set dynamic max shape, max batch size : " << dyn_kv_cache_info_.max_batch_size
               << ", max seq length: " << dyn_kv_cache_info_.max_seq_len_size;
  return true;
}

bool UpdateInputShapeOption(const FuncGraphPtr &func_graph,
                            const std::vector<std::pair<std::string, tensor::TensorPtr>> &ref_data_tensors,
                            std::map<std::string, std::string> *ge_options_ptr,
                            const std::shared_ptr<mindspore::Context> &context, ConfigInfos config_infos) {
  if (ge_options_ptr == nullptr) {
    MS_LOG(ERROR) << "Input argument ge_options_ptr cannot be nullptr";
    return false;
  }
  std::string input_shape_str;
  std::vector<GeDynamicShapeInfo> input_shapes;
  if (!GeDynamicUtils::GetGraphInputShapes(context, config_infos, &input_shapes, &input_shape_str)) {
    MS_LOG(ERROR) << "Failed to get input shape from AscendDeviceInfo or config file";
    return false;
  }
  std::map<std::string, std::string> shape_map;
  if (input_shapes.empty()) {
    MS_LOG(INFO) << "Not found input shape in AscendDeviceInfo or config file";
    if (!dyn_kv_cache_info_.dynamic_kv_cache) {
      return true;
    }
    auto inputs = func_graph->get_inputs();
    bool dyn_input = false;
    for (auto &item : inputs) {
      auto shape = FuncGraphUtils::GetTensorShape({item, 0});
      if (std::any_of(shape.begin(), shape.end(), [](auto dim) { return dim < 0; })) {
        dyn_input = true;
      }
      shape_map[item->fullname_with_scope()] = lite::VectorToStrJoin(shape, ",");
    }
    if (!dyn_input) {
      MS_LOG(INFO) << "Current model has no dynamic inputs and there is no ge.inputShape set in config, skip update "
                      "ge.inputShape option for dynamic KVCache";
      return true;
    }
  } else {
    for (auto &item : input_shapes) {
      shape_map[item.name] = item.shape_str;
    }
  }
  for (auto &item : ref_data_tensors) {
    ShapeVector ref_dyn_shape = item.second->shape_c();
    SetRefShape(&ref_dyn_shape, true, item.first);
    shape_map[item.first] = lite::VectorToStrJoin(ref_dyn_shape, ",");
  }
  std::string new_input_shape_str = lite::MapToStrJoin(shape_map, ":", ";");
  GeDynamicUtils::UpdateGraphInputShapes(context, &config_infos, new_input_shape_str);
  (*ge_options_ptr)["ge.inputShape"] = new_input_shape_str;
  MS_LOG(INFO) << "Update ge.inputShape to " << new_input_shape_str;
  return true;
}

bool InitRealShapeParam(const std::vector<tensor::Tensor> &inputs) {
  if (!dyn_kv_cache_info_.dynamic_kv_cache) {
    return true;
  }
  auto input_0_shape = inputs[0].shape_c();
  if (input_0_shape.size() != kShape2dDims) {
    MS_LOG(ERROR) << "Expected input 0 shape to be [bs, seq_length], but got " << input_0_shape;
    return false;
  }
  dyn_kv_cache_info_.real_batch_size = input_0_shape.at(Index0);
  MS_LOG(INFO) << "Real batch size : " << dyn_kv_cache_info_.real_batch_size;
  dyn_kv_cache_info_.real_seq_len_size = input_0_shape.at(Index1);
  MS_LOG(INFO) << "Real seq length size : " << dyn_kv_cache_info_.real_seq_len_size;
  return true;
}

bool InitInputDataTensor(const std::vector<tensor::Tensor> &inputs, std::vector<::ge::Tensor> *ge_inputs,
                         std::vector<::ge::Tensor> *ge_outputs) {
  if (inputs_buffer_infos_.size() != inputs.size()) {
    MS_LOG(ERROR) << "Input data info size " << inputs_buffer_infos_.size() << " != inputs size " << inputs.size();
    return false;
  }
  if (memory_manager_ == nullptr) {
    MS_LOG(ERROR) << "Memory manager or context manager is nullptr";
    return false;
  }
  for (size_t i = 0; i < inputs.size(); i++) {
    auto &input = inputs[i];
    MS_LOG(INFO) << "Input " << i << " shape " << tensor::ShapeToString(input.shape_c()) << ", datatype "
                 << input.data_type();
    auto tensor_size = input.Size();
    auto &input_info = inputs_buffer_infos_[i];
    if (input_info.max_size < tensor_size) {
      MS_LOG(ERROR) << "Input " << i << " data size invalid, graph size " << input_info.max_size << ", given size "
                    << tensor_size;
      return false;
    }
    if (!memory_manager_->MemcpyHost2Device(input_info.device_addr, input_info.max_size, input.data_c(), tensor_size)) {
      return false;
    }

    SetGeTensorShape(&input_info.ge_tensor, input.shape_c());
    ge_inputs->push_back(input_info.ge_tensor);
  }
  for (auto &item : ref_data_infos_) {
    if (dyn_kv_cache_info_.dynamic_kv_cache) {
      ShapeVector ref_real_shape =
        device::ascend::TransformUtil::ConvertGeShape(item.ge_tensor.GetTensorDesc().GetShape());
      SetRefShape(&ref_real_shape, false, item.name);
      SetGeTensorShape(&item.ge_tensor, ref_real_shape);
      MS_LOG(INFO) << "Update RefData Input " << item.name << " shape to " << tensor::ShapeToString(ref_real_shape);
    }
    ge_inputs->push_back(item.ge_tensor);
  }
  if (!dyn_kv_cache_info_.is_ge_graph_static_) {
    ge_outputs->resize(outputs_buffer_infos_.size());
    for (auto &ge_tensor : *ge_outputs) {
      auto ret = ge_tensor.SetData(nullptr, 0U, [](uint8_t *) -> void {});
      if (ret != ge::GRAPH_SUCCESS) {
        MS_LOG(ERROR) << "Failed to call ge::Tensor SetData(nullptr, 0, DeleteFunc) for output";
        return false;
      }
    }
  } else {
    for (auto &output : outputs_buffer_infos_) {
      ge_outputs->push_back(output.ge_tensor);
    }
  }
  return true;
}

bool SyncDeviceOutputsToHost(std::vector<tensor::Tensor> *outputs, std::vector<::ge::Tensor> *ge_outputs) {
  UpdateOutputShapeInfo(ge_outputs);

  size_t output_size = outputs_buffer_infos_.size();
  if (!outputs->empty()) {
    if (outputs->size() != output_size) {
      MS_LOG(ERROR) << "Invalid output size, outputs' size " << outputs->size() << "ge tensor size " << output_size;
      return false;
    }
    // cppcheck-suppress cppcheckError
    for (size_t i = 0; i < output_size; ++i) {
      auto &output_info = outputs_buffer_infos_[i];
      auto &output = (*outputs)[i];
      if (output.Size() < output_info.max_size) {
        MS_LOG(EXCEPTION) << "Output node " << i << "'s mem size " << output.Size()
                          << " is less than actual output size " << output_info.max_size;
      }
      if ((*outputs)[i].data_c() == nullptr) {
        MS_LOG(ERROR) << "Output data ptr is nullptr.";
        return false;
      }
      auto mem_ret = memory_manager_->MemcpyDevice2Host(reinterpret_cast<uint8_t *>(output.data_c()), output.Size(),
                                                        output_info.device_addr, output_info.max_size);
      if (!mem_ret) {
        MS_LOG(ERROR) << "Failed to copy output data, dst size: " << output.Size()
                      << ", src size: " << output_info.max_size;
        return false;
      }
      MS_LOG(INFO) << "Output " << i << " shape " << tensor::ShapeToString(output_info.shape) << ", datatype "
                   << output_info.dtype;
    }
  } else {
    for (size_t i = 0; i < output_size; i++) {
      auto &output_info = outputs_buffer_infos_[i];
      tensor::Tensor ms_tensor(output_info.dtype, output_info.shape);
      auto mem_ret =
        memory_manager_->MemcpyDevice2Host(reinterpret_cast<uint8_t *>(ms_tensor.data_c()), ms_tensor.Size(),
                                           output_info.device_addr, output_info.max_size);
      if (!mem_ret) {
        MS_LOG(ERROR) << "Failed to copy output data, dst size: " << ms_tensor.Size()
                      << ", src size: " << output_info.max_size;
        return false;
      }
      MS_LOG(INFO) << "Output " << i << " shape " << tensor::ShapeToString(output_info.shape) << ", datatype "
                   << output_info.dtype;
      outputs->push_back(ms_tensor);
    }
  }
  return true;
}

void UpdateOutputShapeInfo(std::vector<::ge::Tensor> *ge_outputs) {
  MS_CHECK_TRUE_RET_VOID(ge_outputs != nullptr);
  MS_CHECK_TRUE_RET_VOID(ge_outputs->size() >= outputs_buffer_infos_.size());
  MS_LOG(INFO) << "Update output dtype and shape.";
  for (size_t i = 0; i < outputs_buffer_infos_.size(); i++) {
    auto &output_info = outputs_buffer_infos_[i];
    auto &ge_output = ge_outputs->at(i);
    auto ge_tensor_desc = ge_output.GetTensorDesc();
    output_info.shape = device::ascend::TransformUtil::ConvertGeShape(ge_tensor_desc.GetShape());
    output_info.dtype = device::ascend::TransformUtil::ConvertGeDataType(ge_tensor_desc.GetDataType());
    output_info.max_size = SizeOf(output_info.shape) * GetDataTypeSize(output_info.dtype);
    auto out_device = ge_output.GetData();
    if (dyn_kv_cache_info_.is_ge_graph_static_ && out_device != output_info.device_addr) {
      MS_LOG(WARNING) << "GE output device address not equal malloc device memory when graph is static";
    }
    output_info.device_addr = out_device;
    MS_LOG(INFO) << "Update output_" << i << " dtype: " << output_info.dtype << ", shape: " << output_info.shape;
  }
}

bool SetGeTensorShape(GeTensor *ge_tensor, ShapeVector shape) {
  MS_CHECK_TRUE_RET(ge_tensor != nullptr, false);
  auto ge_desc = ge_tensor->GetTensorDesc();
  ge::Shape new_ge_shape(shape);
  ge_desc.Update(new_ge_shape);
  ge_desc.SetOriginShape(new_ge_shape);
  ge_tensor->SetTensorDesc(ge_desc);
  MS_LOG(INFO) << "In SetGeTensorShape update ge shape to :" << shape;
  return true;
}

bool InitMemoryContextManager(int64_t session_id, uint32_t device_id) {
  auto session_context = GeSessionManager::GetGeSessionContext(session_id);
  if (session_context != nullptr) {
    memory_manager_ = session_context->memory_manager.lock();
    context_manager_ = session_context->context_manager.lock();
  }
  if (memory_manager_ == nullptr) {
    memory_manager_ = std::make_shared<GeMemoryManager>();
    if (memory_manager_ == nullptr) {
      MS_LOG(ERROR) << "Failed to create memory manager";
      return false;
    }
    if (session_context != nullptr) {
      session_context->memory_manager = memory_manager_;
    }
  }
  if (context_manager_ == nullptr) {
    context_manager_ = std::make_shared<GeContextManager>();
    if (context_manager_ == nullptr) {
      MS_LOG(ERROR) << "Failed to create context manager";
      return false;
    }
    if (!context_manager_->InitContext(device_id)) {
      MS_LOG(ERROR) << "Failed to init device";
      return false;
    }
    if (session_context != nullptr) {
      session_context->context_manager = context_manager_;
    }
  }
  if (!context_manager_->SetContext()) {
    MS_LOG(ERROR) << "Failed to set ge context";
    return false;
  }
  return true;
}

bool InitInputDeviceTensor(const FuncGraphPtr &anf_graph) {
  MS_LOG(INFO) << "Call InitInputDeviceTensor start.";
  auto inputs = anf_graph->get_inputs();
  inputs_buffer_infos_.resize(inputs.size());
  for (size_t i = 0; i < inputs.size(); i++) {
    auto &input_info = inputs_buffer_infos_[i];
    auto shape = FuncGraphUtils::GetTensorShape({inputs[i], 0});

    /* set max_batch size and max_seq_len for dyn shape */
    std::vector<int64_t> new_shape;
    for (size_t j = 0; j < shape.size(); j++) {
      if (shape[j] == abstract::Shape::kShapeDimAny) {
        new_shape.push_back(dyn_kv_cache_info_.max_seq_len_size);
      } else {
        new_shape.push_back(shape[j]);
      }
    }

    MS_LOG(INFO) << "Init input_" << i << " buffer for ge, change shape: " << shape << " -> " << new_shape;
    auto dtype = static_cast<TypeId>(FuncGraphUtils::GetTensorDataType({inputs[i], 0}));
    if (!InitInOutDeviceBuffer("Input " + std::to_string(i), new_shape, dtype, &input_info)) {
      return false;
    }
  }
  return true;
}

bool InitOutputDeviceTensor(const FuncGraphPtr &anf_graph, uint32_t graph_id,
                            const std::shared_ptr<ge::Session> &ge_session) {
  MS_LOG(INFO) << "Call GE GetCompiledGraphSummary start, graph id " << graph_id;
  auto graph_summary = ge_session->GetCompiledGraphSummary(graph_id);
  if (graph_summary == nullptr) {
    MS_LOG(ERROR) << "Failed to call GE GetCompiledGraphSummary, graph id " << graph_id
                  << ", error: " << ge::GEGetErrorMsg();
    return false;
  }
  MS_LOG(INFO) << "Call GE GetCompiledGraphSummary end, graph id " << graph_id;
  dyn_kv_cache_info_.is_ge_graph_static_ = graph_summary->IsStatic();
  MS_LOG(INFO) << "GE graph is static :" << dyn_kv_cache_info_.is_ge_graph_static_ << ", graph id: " << graph_id;
  std::vector<AnfWithOutIndex> outputs;
  if (!FuncGraphUtils::GetFuncGraphOutputs(anf_graph, &outputs)) {
    MS_LOG(ERROR) << "Failed to get func graph outputs";
    return false;
  }
  outputs_buffer_infos_.resize(outputs.size());
  if (dyn_kv_cache_info_.is_ge_graph_static_) {
    std::vector<::ge::Shape> ge_shapes;
    auto ge_status = graph_summary->GetOutputShapes(ge_shapes);
    if (ge_status != ge::GRAPH_SUCCESS) {
      MS_LOG(ERROR) << "Failed to call GetOutputShapes, status: " << ge_status;
      return false;
    }
    if (outputs.size() != ge_shapes.size()) {
      MS_LOG(ERROR) << "Output count got from graph " << outputs.size() << " != that " << ge_shapes.size()
                    << " got from GE";
      return false;
    }
    for (size_t i = 0; i < outputs.size(); i++) {
      auto &output_info = outputs_buffer_infos_[i];
      auto shape = ge_shapes[i].GetDims();
      auto dtype = static_cast<TypeId>(FuncGraphUtils::GetTensorDataType(outputs[i]));
      if (!InitInOutDeviceBuffer("Output " + std::to_string(i), shape, dtype, &output_info)) {
        return false;
      }
    }
  }
  return true;
}

bool InitInOutDeviceBuffer(const std::string &name, const ShapeVector &shape, TypeId dtype,
                           InOutBufferInfo *buffer_info) {
  MS_CHECK_TRUE_RET(buffer_info != nullptr, false);
  auto &info = *buffer_info;
  auto desc = device::ascend::TransformUtil::GetGeTensorDesc(shape, dtype, kOpFormat_NCHW);
  if (desc == nullptr) {
    MS_LOG(ERROR) << "Failed to get Tensor Desc";
    return false;
  }
  auto tensor_size = SizeOf(shape) * GetDataTypeSize(dtype);
  if (tensor_size <= 0) {
    MS_LOG(INFO) << "Failed to calculate " << name << " tensor size, shape " << ShapeVectorToStr(shape)
                 << ", date type " << dtype;
    return false;
  }
  desc->SetPlacement(::ge::kPlacementDevice);
  auto ret = info.ge_tensor.SetTensorDesc(*desc);
  if (ret != ACL_ERROR_NONE) {
    MS_LOG(ERROR) << "Failed to call ge::Tensor::SetTensorDesc, ret " << ret;
    return false;
  }
  info.device_addr = memory_manager_->MallocDeviceMemory(name, tensor_size);
  if (info.device_addr == nullptr) {
    MS_LOG(ERROR) << "Failed to malloc device memory for " << name << ", memory size " << tensor_size
                  << ", tensor shape " << shape;
    return false;
  }
  ret = info.ge_tensor.SetData(reinterpret_cast<uint8_t *>(info.device_addr), tensor_size, [](uint8_t *) -> void {});
  if (ret != ge::GRAPH_SUCCESS) {
    MS_LOG(ERROR) << "Failed to call ge::Tensor SetData(uint8_t*, size, DeleteFunc), data size " << tensor_size;
    return false;
  }
  info.max_size = tensor_size;
  info.shape = shape;
  info.dtype = dtype;
  return true;
}

bool RunGraphWithStreamAsync(uint32_t graph_id, void *stream, const std::vector<GeTensor> &inputs,
                             std::vector<GeTensor> *outputs, const std::shared_ptr<ge::Session> &ge_session) {
  MS_EXCEPTION_IF_NULL(outputs);
  for (auto ge_input : inputs) {
    MS_LOG(INFO) << "In ge graph " << graph_id << ", input for RunGraphWithStreamAsync : "
                 << tensor::ShapeToString(
                      device::ascend::TransformUtil::ConvertGeShape(ge_input.GetTensorDesc().GetShape()));
  }
  MS_LOG(INFO) << "Run the graph in GE with " << inputs.size() << " inputs";
  struct timeval start_time;
  (void)gettimeofday(&start_time, nullptr);

  ge::Status ret = ge_session->RunGraphWithStreamAsync(graph_id, stream, inputs, *outputs);
  if (ret != ge::GRAPH_SUCCESS) {
    MS_LOG(ERROR) << "Call GE RunGraphWithStreamAsync Failed, ret is: " << ret;
    return false;
  }
  if (!context_manager_->SyncStream(stream)) {
    MS_LOG(ERROR) << "Sync stream for RunGraphWithStreamAsync failed";
    return false;
  }
  struct timeval end_time;
  (void)gettimeofday(&end_time, nullptr);
  const uint64_t kUSecondInSecond = 1000000;
  uint64_t cost = kUSecondInSecond * static_cast<uint64_t>(end_time.tv_sec - start_time.tv_sec);
  cost += static_cast<uint64_t>(end_time.tv_usec - start_time.tv_usec);
  MS_LOG(INFO) << "Call GE RunGraphWithStreamAsync Success in " << cost << " us, GE outputs num: " << outputs->size()
               << ", graph id: " << graph_id;

  return true;
}

std::vector<std::string> GetRefDataNames() {
  std::vector<std::string> ref_data_names;
  std::transform(ref_data_infos_.begin(), ref_data_infos_.end(), std::back_inserter(ref_data_names),
                 [](auto &item) { return item.name; });
  return ref_data_names;
}

DynKVCacheInfo GetDynKVCacheInfo() { return dyn_kv_cache_info_; }

std::vector<RefDataInfo> &GetRefDataInfos() { return ref_data_infos_; }
}  // namespace mindspore
