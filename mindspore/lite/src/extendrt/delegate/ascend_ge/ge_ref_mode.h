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

#ifndef MINDSPORE_LITE_SRC_EXTENDRT_DELEGATE_ASCEND_GE_GE_REF_MODE_H
#define MINDSPORE_LITE_SRC_EXTENDRT_DELEGATE_ASCEND_GE_GE_REF_MODE_H

#include <cstdint>
#include <vector>
#include <string>
#include <utility>
#include <map>
#include <memory>
#include "src/common/config_infos.h"
#include "src/common/common.h"
#include "src/extendrt/delegate/ascend_ge/ge_memory_manager.h"
#include "src/extendrt/delegate/ascend_ge/ge_context_manager.h"
#include "mindspore/core/include/base/base.h"
#include "mindspore/ccsrc/backend/ge_backend/graph_ir/convert.h"
#include "include/api/context.h"

namespace mindspore {
struct RefDataInfo {
  std::string name;
  ShapeVector shape;
  ShapeVector dyn_shape;
  TypeId dtype = kTypeUnknown;
  tensor::TensorPtr host_data = nullptr;  // will be released after device tensor allocated
  size_t offset = 0;
  size_t size = 0;
  GeTensor ge_tensor;
};

struct DynKVCacheInfo {
  bool dynamic_kv_cache = false;
  bool batch_size_dyn = false;
  bool seq_length_dyn = false;
  bool is_ge_graph_static_ = false;
  int64_t real_batch_size = -1;
  int64_t real_seq_len_size = -1;
  int64_t max_batch_size = 32;
  int64_t max_seq_len_size = 4096;
  std::vector<std::vector<int64_t>> dynamic_kv_cache_dims;
  std::string kv_cache_layout = lite::kKVCacheLayoutBNSD;
};

struct InOutBufferInfo {
  ShapeVector shape;
  TypeId dtype = kTypeUnknown;
  void *device_addr = nullptr;
  size_t max_size = 0;
  GeTensor ge_tensor;
};

void SetRefShape(std::vector<int64_t> *ref_shape, bool dyn, std::string tensor_name);
bool SetDynamicKVCache(const FuncGraphPtr &func_graph);
bool CheckRefDataInfo();
bool InitRefDataList(const std::vector<std::pair<std::string, tensor::TensorPtr>> &ref_data_tensors);
bool InitRefDataDeviceTensor();
bool InitRefDataContext(const FuncGraphPtr &func_graph,
                        const std::vector<std::pair<std::string, tensor::TensorPtr>> &ref_data_tensors,
                        std::map<std::string, std::string> *ge_options_ptr,
                        const std::shared_ptr<mindspore::Context> &context, ConfigInfos config_infos);
bool BuildGraphRefMode(const FuncGraphPtr &anf_graph, uint32_t graph_id, const std::shared_ptr<ge::Session> &ge_session,
                       int64_t session_id, uint32_t device_id);
bool RunGraphRefMode(uint32_t graph_id, const std::vector<tensor::Tensor> &inputs, std::vector<tensor::Tensor> *outputs,
                     const std::shared_ptr<ge::Session> &ge_session);
bool InitMaxShapeParam(const ConfigInfos &config_infos);
bool UpdateInputShapeOption(const FuncGraphPtr &func_graph,
                            const std::vector<std::pair<std::string, tensor::TensorPtr>> &ref_data_tensors,
                            std::map<std::string, std::string> *ge_options_ptr,
                            const std::shared_ptr<mindspore::Context> &context, ConfigInfos config_infos);
bool InitRealShapeParam(const std::vector<tensor::Tensor> &inputs);
bool InitInputDataTensor(const std::vector<tensor::Tensor> &inputs, std::vector<::ge::Tensor> *ge_inputs,
                         std::vector<::ge::Tensor> *ge_outputs);
bool SyncDeviceOutputsToHost(std::vector<tensor::Tensor> *outputs, std::vector<::ge::Tensor> *ge_outputs);
void UpdateOutputShapeInfo(std::vector<::ge::Tensor> *ge_outputs);
bool SetGeTensorShape(GeTensor *ge_tensor, ShapeVector shape);
bool InitMemoryContextManager(int64_t session_id, uint32_t device_id);
bool InitInputDeviceTensor(const FuncGraphPtr &anf_graph);
bool InitOutputDeviceTensor(const FuncGraphPtr &anf_graph, uint32_t graph_id,
                            const std::shared_ptr<ge::Session> &ge_session);
bool InitInOutDeviceBuffer(const std::string &name, const ShapeVector &shape, TypeId dtype,
                           InOutBufferInfo *buffer_info);
bool RunGraphWithStreamAsync(uint32_t graph_id, void *stream, const std::vector<GeTensor> &inputs,
                             std::vector<GeTensor> *outputs, const std::shared_ptr<ge::Session> &ge_session);
std::vector<std::string> GetRefDataNames();
DynKVCacheInfo GetDynKVCacheInfo();
std::vector<RefDataInfo> &GetRefDataInfos();
}  // namespace mindspore

#endif  // MINDSPORE_LITE_SRC_EXTENDRT_DELEGATE_ASCEND_GE_GE_REF_MODE_H
