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
 * limitations under the cense.
 */

#include "src/litert/cache_generator.h"
#include <map>
#include <fstream>
#include <sys/stat.h>
#include "src/common/ops/cache/op_parameter_cache.h"
#include "src/common/log_adapter.h"
#include "schema/inner/cache_generated.h"
#include "src/executor/sub_graph_kernel.h"

namespace mindspore {
namespace lite {
namespace cache {
namespace {
constexpr size_t kMaxNum1024 = 1024;
}
CacheGenerator::~CacheGenerator() {
  if (cache_container_) {
    delete cache_container_;
  }
  cache_container_ = nullptr;
}

int CacheGenerator::Init() {
  if (cache_container_ != nullptr) {
    MS_LOG(ERROR) << "CacheGenerator's cacheContainer is not a nullptr.";
    return RET_ERROR;
  }
  cache_container_ = new (std::nothrow) mindspore::cache::CacheT();
  if (cache_container_ == nullptr) {
    MS_LOG(ERROR) << "CacheGenerator init failed.";
    return RET_NULL_PTR;
  }
  return RET_OK;
}

int CacheGenerator::CacheGraphProperty(bool train_model, bool control_flow_model, bool infer_shape_done,
                                       bool infer_along_running) {
  if (cache_container_ == nullptr) {
    MS_LOG(ERROR) << "CacheGenerator's cacheContainer is a nullptr.";
    return RET_NULL_PTR;
  }
  if (train_model || control_flow_model) {
    MS_LOG(ERROR) << "Current only support inference-model with one graph.";
    return RET_NOT_SUPPORT;
  }
  if (cache_container_->modelProperty == nullptr) {
    cache_container_->modelProperty = std::make_unique<mindspore::cache::ModelPropertyT>();
  }
  MS_CHECK_TRUE_MSG(cache_container_->modelProperty != nullptr, RET_NULL_PTR, "ModelProperty is a nullptr.");
  cache_container_->modelProperty->trainModel = train_model;
  cache_container_->modelProperty->controlFlowModel = control_flow_model;
  cache_container_->modelProperty->inferShapeDone = infer_shape_done;
  cache_container_->modelProperty->inferAlongRunning = infer_along_running;
  return RET_OK;
}

int CacheGenerator::CacheGraphStructure(const Model *model, const std::vector<Tensor *> &tensors,
                                        const std::vector<kernel::KernelExec *> &kernels) {
  if (!CheckCanCache(model, kernels)) {
    MS_LOG(ERROR) << "Cache graph-structure failed.";
    return RET_NOT_SUPPORT;
  }
  auto ret = CacheTensor(model, tensors);
  MS_CHECK_TRUE_MSG(ret == RET_OK, ret, "Cache Tensor failed.");
  std::map<Tensor *, int> tensor_map;
  for (size_t i = 0; i < tensors.size(); ++i) {
    tensor_map[tensors[i]] = static_cast<int>(i);
  }
  std::map<kernel::KernelExec *, int> sub_graph_map;
  std::vector<kernel::KernelExec *> lower_kernels;
  for (size_t i = 0; i < kernels.size(); ++i) {
    sub_graph_map[kernels[i]] = static_cast<int>(i);
    auto &nodes = static_cast<kernel::SubGraphKernel *>(kernels[i])->nodes();
    (void)lower_kernels.insert(lower_kernels.end(), nodes.begin(), nodes.end());
  }
  std::map<kernel::KernelExec *, int> kernel_map;
  for (size_t i = 0; i < lower_kernels.size(); ++i) {
    kernel_map[lower_kernels[i]] = static_cast<int>(i);
  }
  ret = CacheKernel(lower_kernels, kernel_map, tensor_map);
  MS_CHECK_TRUE_MSG(ret == RET_OK, ret, "Cache kernel failed.");
  ret = CacheSubGraph(kernels, kernel_map, tensor_map);
  MS_CHECK_TRUE_MSG(ret == RET_OK, ret, "Cache sub-graph failed.");
  return RET_OK;
}

int CacheGenerator::CacheDataInKernel(const kernel::Kernel *kernel, int key, void *data, size_t length) {
  if (kernel == nullptr || data == nullptr) {
    MS_LOG(ERROR) << "Existing parameter is a nullptr.";
    return RET_NULL_PTR;
  }
  if (kernel_map_.find(kernel) == kernel_map_.end()) {
    MS_LOG(ERROR) << "Current kernel cannot be found.";
    return RET_NOT_FIND_OP;
  }
  auto item = std::make_unique<mindspore::cache::CacheMapT>();
  if (item == nullptr) {
    MS_LOG(ERROR) << "Create CacheMapT failed.";
    return RET_NULL_PTR;
  }
  item->kernelIndex = kernel_map_[kernel];
  item->key = key;
  auto offset = cache_container_->data.size();
  item->dataOffset = static_cast<int>(offset);
  auto total_size = offset + length;
  cache_container_->data.resize(total_size);
  (void)memcpy(cache_container_->data.data() + offset, data, length);
  cache_container_->cacheDetails.push_back(std::move(item));
  return RET_OK;
}

bool CacheGenerator::CheckCanCache(const Model *model, const std::vector<kernel::KernelExec *> &kernels) {
  if (model == nullptr) {
    MS_LOG(ERROR) << "Model is a nullptr.";
    return false;
  }

  return std::all_of(kernels.begin(), kernels.end(), [](kernel::KernelExec *kernel) {
    return kernel != nullptr && kernel->desc().arch == kernel::kCPU &&
           (kernel->subgraph_type() == kernel::kCpuFP16SubGraph || kernel->subgraph_type() == kernel::kCpuFP32SubGraph);
  });
}

bool CacheGenerator::IsNeedCacheTensorData(schema::Tensor *origin, Tensor *tensor) {
  MS_ASSERT(tensor != nullptr);
  if (tensor->data() == nullptr || tensor->Size() == 0) {
    return false;
  }
  return origin == nullptr || origin->data() == nullptr || origin->data()->size() == 0;
}

int CacheGenerator::CacheTensor(const Model *model, const std::vector<Tensor *> &tensors) {
  auto schema_tensors = model->graph_.all_tensors_;
  if (schema_tensors.size() < tensors.size()) {
    MS_LOG(ERROR) << "Tensor's num is invalid.";
    return RET_ERROR;
  }
  auto CoreFunc = [this](schema::Tensor *origin, Tensor *tensor) {
    auto cache_tensor = std::make_unique<mindspore::cache::TensorT>();
    MS_CHECK_TRUE_MSG(cache_tensor != nullptr, false, "Create cache-tensor failed.");
    cache_tensor->refCount = tensor->init_ref_count();
    cache_tensor->dataType = tensor->data_type();
    cache_tensor->shape = tensor->shape();
    if (IsNeedCacheTensorData(origin, tensor)) {
      cache_tensor->data.resize(tensor->Size());
      (void)memcpy(cache_tensor->data.data(), tensor->data(), tensor->Size());
    }
    cache_container_->tensors.push_back(std::move(cache_tensor));
    return true;
  };
  for (size_t i = 0; i < schema_tensors.size(); ++i) {
    if (!CoreFunc(schema_tensors[i], tensors[i])) {
      MS_LOG(ERROR) << "Cache Tensor failed.";
      return RET_ERROR;
    }
  }
  for (size_t i = schema_tensors.size(); i < tensors.size(); ++i) {
    if (!CoreFunc(nullptr, tensors[i])) {
      MS_LOG(ERROR) << "Cache Tensor failed.";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int CacheGenerator::CacheKernel(const std::vector<kernel::KernelExec *> &kernels,
                                const std::map<kernel::KernelExec *, int> &kernel_map,
                                const std::map<Tensor *, int> &tensor_map) {
  std::vector<OpParameter *> op_parameters;
  for (auto kernel : kernels) {
    op_parameters.push_back(kernel->op_parameter());
    auto cache_kernel = std::make_unique<mindspore::cache::KernelT>();
    MS_CHECK_TRUE_MSG(cache_kernel != nullptr, false, "Create cache-kernel failed.");
    if (kernel->desc().arch != kernel::kCPU) {
      MS_LOG(ERROR) << "Current only support CPU cache.";
      return RET_NOT_SUPPORT;
    }
    cache_kernel->archType = mindspore::cache::ArchType_CPU;
    cache_kernel->dataType = kernel->desc().data_type;
    cache_kernel->format = kernel->desc().format;
    auto &in_tensors = kernel->in_tensors();
    (void)std::transform(in_tensors.begin(), in_tensors.end(), std::back_inserter(cache_kernel->inTensors),
                         [&tensor_map](Tensor *tensor) { return tensor_map.at(tensor); });
    auto &out_tensors = kernel->out_tensors();
    (void)std::transform(out_tensors.begin(), out_tensors.end(), std::back_inserter(cache_kernel->outTensors),
                         [&tensor_map](Tensor *tensor) { return tensor_map.at(tensor); });
    auto &in_kernels = kernel->in_kernels();
    (void)std::transform(in_kernels.begin(), in_kernels.end(), std::back_inserter(cache_kernel->inKernels),
                         [&kernel_map](kernel::KernelExec *key) { return kernel_map.at(key); });
    auto &out_kernels = kernel->out_kernels();
    (void)std::transform(out_kernels.begin(), out_kernels.end(), std::back_inserter(cache_kernel->outKernels),
                         [&kernel_map](kernel::KernelExec *key) { return kernel_map.at(key); });
    cache_container_->kernels.push_back(std::move(cache_kernel));
  }
  OpParameterCache op_cache;
  return op_cache.Cache(op_parameters, cache_container_);
}

int CacheGenerator::CacheSubGraph(const std::vector<kernel::KernelExec *> &kernels,
                                  const std::map<kernel::KernelExec *, int> &kernel_map,
                                  const std::map<Tensor *, int> &tensor_map) {
  std::map<kernel::KernelExec *, int> subgraph_map;
  for (size_t i = 0; i < kernels.size(); ++i) {
    subgraph_map[kernels[i]] = static_cast<int>(i);
  }
  for (auto kernel : kernels) {
    auto sub_graph = static_cast<kernel::SubGraphKernel *>(kernel);
    auto cache_sub_graph = std::make_unique<mindspore::cache::SubGraphT>();
    MS_CHECK_TRUE_MSG(cache_sub_graph != nullptr, false, "Create cache-sub-graph failed.");
    cache_sub_graph->archType = mindspore::cache::ArchType_CPU;
    cache_sub_graph->dataType =
      sub_graph->subgraph_type() == kernel::kCpuFP16SubGraph ? kNumberTypeFloat16 : kNumberTypeFloat32;
    cache_sub_graph->format = sub_graph->desc().format;
    auto &in_tensors = kernel->in_tensors();
    (void)std::transform(in_tensors.begin(), in_tensors.end(), std::back_inserter(cache_sub_graph->inTensors),
                         [&tensor_map](Tensor *tensor) { return tensor_map.at(tensor); });
    auto &out_tensors = kernel->out_tensors();
    (void)std::transform(out_tensors.begin(), out_tensors.end(), std::back_inserter(cache_sub_graph->outTensors),
                         [&tensor_map](Tensor *tensor) { return tensor_map.at(tensor); });
    auto &in_kernels = kernel->in_kernels();
    (void)std::transform(in_kernels.begin(), in_kernels.end(), std::back_inserter(cache_sub_graph->inKernels),
                         [&subgraph_map](kernel::KernelExec *key) { return subgraph_map.at(key); });
    auto &out_kernels = kernel->out_kernels();
    (void)std::transform(out_kernels.begin(), out_kernels.end(), std::back_inserter(cache_sub_graph->outKernels),
                         [&subgraph_map](kernel::KernelExec *key) { return subgraph_map.at(key); });
    auto &nodes = sub_graph->nodes();
    (void)std::transform(nodes.begin(), nodes.end(), std::back_inserter(cache_sub_graph->kernels),
                         [&kernel_map](kernel::KernelExec *key) { return kernel_map.at(key); });
    cache_container_->subGraph.push_back(std::move(cache_sub_graph));
  }
  return RET_OK;
}

int CacheGenerator::CacheFinish(const std::string &file_path) {
  flatbuffers::FlatBufferBuilder builder(kMaxNum1024);
  auto offset = mindspore::cache::Cache::Pack(builder, cache_container_);
  builder.Finish(offset);
  mindspore::cache::FinishCacheBuffer(builder, offset);
  int size = builder.GetSize();
  auto content = builder.GetBufferPointer();
  if (content == nullptr) {
    MS_LOG(ERROR) << "GetBufferPointer nullptr";
    return RET_ERROR;
  }
  std::string filename = file_path;
  if (filename.length() == 0) {
    MS_LOG(ERROR) << "Invalid output path.";
    return RET_ERROR;
  }
#ifndef _MSC_VER
  if (access(filename.c_str(), F_OK) == 0) {
    chmod(filename.c_str(), S_IWUSR);
  }
#endif
  std::ofstream output(filename, std::ofstream::binary);
  if (!output.is_open()) {
    MS_LOG(ERROR) << "Can not open output file: " << filename;
    return RET_ERROR;
  }
  output.write((const char *)content, size);
  if (output.bad()) {
    output.close();
    MS_LOG(ERROR) << "Write output file : " << filename << " failed";
    return RET_ERROR;
  }
  output.close();
#ifndef _MSC_VER
  chmod(filename.c_str(), S_IRUSR);
#endif
  return RET_OK;
}
}  // namespace cache
}  // namespace lite
}  // namespace mindspore
