/**
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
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
 * Limitations under the License.
 */

#include "transform/graph_ir/graph_runner.h"
#include <algorithm>
#include <string>
#include <memory>

#ifndef ENABLE_LITE_ACL
#include "pybind11/pybind11.h"
#endif
#include "utils/log_adapter.h"
#include "include/common/utils/config_manager.h"
#include "sys/time.h"
#include "include/common/utils/utils.h"
#include "include/common/utils/callbacks.h"
#ifdef ENABLE_D
#include "transform/graph_ir/callbacks_ge.h"
#include "common/ge_inner_error_codes.h"
#include "runtime/stream.h"
#include "acl/acl_rt.h"
#include "runtime/mem.h"
#include "runtime/rt.h"
#endif
#include "utils/ms_context.h"
#include "include/common/utils/scoped_long_running.h"
#include "graphengine/inc/external/runtime/rt_error_codes.h"

#ifndef ENABLE_LITE_ACL
namespace py = pybind11;
#endif
namespace mindspore {
namespace transform {
std::shared_ptr<::ge::Session> GraphRunner::NewSession(const SessionOptions &sess_options) {
#ifdef ENABLE_D
  std::shared_ptr<::ge::Session> ret;
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  if (ms_context->backend_policy() == "ge") {
    ret = std::make_shared<::ge::Session>(sess_options);
    if (ret == nullptr) {
      MS_LOG(EXCEPTION) << "Create GE session failed!";
    }
    MS_LOG(INFO) << "Create new GE session success!";
    return ret;
  }
#endif

  MS_LOG(DEBUG) << "no GE client, return nullptr!";
  return nullptr;
}

GraphRunner::GraphRunner(const GraphRunnerOptions &options)
    : options_(options), graph_manager_(DfGraphManager::GetInstance()) {
  if (ConfigManager::GetInstance().parallel_strategy() == ParallelStrategy::ONE_DEVICE) {
    MS_LOG(INFO) << "ME run in ONE_DEVICE strategy mode";
  }
#ifdef ENABLE_D
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
#endif
  if (options.sess_ptr != nullptr) {
    sess_ = options.sess_ptr;
  } else {
#ifdef ENABLE_D
    if (ms_context->backend_policy() == "ge") {
      sess_ = NewSession(options.options);
      if (sess_ == nullptr) {
        MS_LOG(EXCEPTION) << "Graph runner sess_ is nullptr!";
      }
    }
#endif
  }

  std::vector<DfGraphWrapperPtr> wrappers = graph_manager_.GetAllGraphs();
  if (wrappers.empty()) {
    MS_LOG(INFO) << "The GraphManager is empty!!";
    return;
  }
#ifdef ENABLE_D
  if (ms_context->backend_policy() != "ge") {
    return;
  }
  // register the callback function
  if (sess_->RegisterCallBackFunc(callbacks::kCheckPoint, callbacks::CheckpointSaveCallback) != ::ge::GRAPH_SUCCESS) {
    MS_LOG(EXCEPTION) << "Register callback failed!";
  }
  if (sess_->RegisterCallBackFunc(callbacks::kSummary, callbacks::SummarySaveCallback) != ::ge::GRAPH_SUCCESS) {
    MS_LOG(EXCEPTION) << "Register summary callback failed!";
  }

  for (auto &it : wrappers) {
    std::set<string> saved_graph = graph_manager_.GetSavedGraphs();
    auto iter_find = saved_graph.find(std::to_string(it->id_));
    if (iter_find != saved_graph.end()) {
      continue;
    }
    graph_manager_.AddSavedGraphs(std::to_string(it->id_));
    if (!it->is_added_to_ge_session_) {
      MS_LOG(INFO) << "Add the graph " << (*it).name_ << " to GE, it's id is: " << (*it).id_;
      (void)sess_->AddGraph(static_cast<uint32_t>(it->id_), *(it->graph_ptr_), it->options_);
      it->is_added_to_ge_session_ = true;
    }
  }
#endif
}

Status GraphRunner::RunGraph(const RunOptions &options, const std::vector<GeTensorPtr> &inputs,
                             std::vector<GeTensorPtr> *outputs) {
  std::string name = options.name;
  if (name.empty()) {
    MS_LOG(ERROR) << "The graph name is null";
    return Status::INVALID_ARGUMENT;
  }

  DfGraphWrapperPtr wrap_ptr = graph_manager_.GetGraphByName(name);
  if (wrap_ptr == nullptr) {
    MS_LOG(ERROR) << "Get graph form DfGraphManager failed!";
    return Status::NOT_FOUND;
  }

  if (wrap_ptr->graph_ptr_ == nullptr) {
    MS_LOG(WARNING) << "The graph is null";
    return Status::NOT_FOUND;
  }

  // call ::ge::RunGraph() to exec a graph;
  std::vector<GeTensor> ge_inputs;
  std::vector<GeTensor> ge_outputs;

  (void)std::transform(inputs.begin(), inputs.end(), std::back_inserter(ge_inputs),
                       [](const GeTensorPtr &i) { return *i; });

  MS_LOG(INFO) << "Run the graph " << name << " in GE with " << ge_inputs.size() << " inputs";

  struct timeval start_time, end_time;
  (void)gettimeofday(&start_time, nullptr);

#ifdef ENABLE_D
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  if (ms_context->backend_policy() == "ge") {
    if (sess_ == nullptr) {
      MS_LOG(ERROR) << "The GE session is null, can't run the graph!";
      return Status::FAILED;
    }

    ::ge::Status ret = sess_->RunGraph(static_cast<uint32_t>(wrap_ptr->id_), ge_inputs, ge_outputs);
    if (ret != ::ge::GRAPH_SUCCESS) {
      MS_LOG(ERROR) << "Call GE RunGraph Failed, ret is: " << ret;
      return Status::FAILED;
    }
  }
#else
  ge_outputs.swap(ge_inputs);
#endif

  (void)gettimeofday(&end_time, nullptr);
  const uint64_t kUSecondInSecond = 1000000;
  uint64_t cost = kUSecondInSecond * static_cast<uint64_t>(end_time.tv_sec - start_time.tv_sec);
  cost += static_cast<uint64_t>(end_time.tv_usec - start_time.tv_usec);
  MS_LOG(INFO) << "Call GE RunGraph Success in " << cost << " us, the GE outputs num is: " << ge_outputs.size();

  (void)std::transform(ge_outputs.begin(), ge_outputs.end(), std::back_inserter(*outputs),
                       [](const GeTensor &ge_tensor) { return std::make_shared<GeTensor>(ge_tensor); });

  return Status::SUCCESS;
}

Status GraphRunner::RunGraphAsync(const RunOptions &options, const std::vector<GeTensorPtr> &inputs,
                                  std::vector<GeTensorPtr> *outputs) {
  std::string name = options.name;
  if (name.empty()) {
    MS_LOG(ERROR) << "The graph name is null";
    return Status::INVALID_ARGUMENT;
  }

  DfGraphWrapperPtr wrap_ptr = graph_manager_.GetGraphByName(name);
  if (wrap_ptr == nullptr) {
    MS_LOG(ERROR) << "Get graph form DfGraphManager failed!";
    return Status::NOT_FOUND;
  }

  if (wrap_ptr->graph_ptr_ == nullptr) {
    MS_LOG(WARNING) << "The graph is null";
    return Status::NOT_FOUND;
  }

  // call ge::RunGraphAsync() to exec a graph;
  std::vector<GeTensor> ge_inputs;
  std::vector<GeTensor> ge_outputs;
#ifdef ENABLE_D
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  if (ConfigManager::GetInstance().dataset_mode() != DS_SINK_MODE) {
    (void)std::transform(inputs.begin(), inputs.end(), std::back_inserter(ge_inputs),
                         [](const GeTensorPtr &i) { return *i; });
  }
#endif
  MS_LOG(INFO) << "Run the graph in GE with " << ge_inputs.size() << " inputs";

  struct timeval start_time, end_time;
  (void)gettimeofday(&start_time, nullptr);

#ifdef ENABLE_D

  if (ms_context->backend_policy() != "ge") {
    return Status::SUCCESS;
  }
  if (sess_ == nullptr) {
    MS_LOG(ERROR) << "The GE session is null, can't run the graph!";
    return Status::FAILED;
  }

  std::function<void(uint8_t *)> delete_func = [](uint8_t *ptr) {
    if (ptr != nullptr) {
      aclrtFree(ptr);
    }
  };

  void *output_device_ptr = nullptr;
  for (auto input : ge_inputs) {
    auto size = input.GetSize();
    auto host_ptr = input.GetData();
    void *input_device_ptr = nullptr;
    auto alc_ret = aclrtMalloc(&input_device_ptr, size, ACL_MEM_MALLOC_NORMAL_ONLY);
    if (alc_ret != ACL_ERROR_NONE) {
      MS_LOG(ERROR) << "malloc input fail, size: " << size << ",ret: " << alc_ret;
      return Status::FAILED;
    }
    auto ret_rt_memcpy = aclrtMemcpy(input_device_ptr, size, host_ptr, size, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret_rt_memcpy != RT_ERROR_NONE) {
      MS_LOG(ERROR) << "memcpy failed, ret: " << ret_rt_memcpy;
      return Status::FAILED;
    }
    input.SetData((uint8_t *)input_device_ptr, size, delete_func);
    // set last input address to output address
    // output_device_ptr = input_device_ptr;
  }

  auto input = ge_inputs[0];
  auto output_desc = input.GetTensorDesc();
  GeTensor ge_output;
  ge_output.SetTensorDesc(output_desc);
  auto size = input.GetSize();

  auto alc_ret = aclrtMalloc(&output_device_ptr, input.GetSize(), ACL_MEM_MALLOC_NORMAL_ONLY);
  if (alc_ret != ACL_ERROR_NONE) {
    MS_LOG(ERROR) << "malloc input fail, size: " << size << ",ret: " << alc_ret;
    return Status::FAILED;
  }
  ge_output.SetData((uint8_t *)output_device_ptr, size, delete_func);
  ge_outputs.emplace_back(ge_output);

  aclrtStream stream = nullptr;
  auto ret_sc = aclrtCreateStream(&stream);
  if (ret_sc != RT_ERROR_NONE) {
    MS_LOG(ERROR) << "Call rtStreamCreate, ret[" << (ret_sc) << "]";
    return Status::FAILED;
  }

  auto ret_rg = sess_->RunGraphWithStreamAsync(static_cast<uint32_t>(wrap_ptr->id_), stream, ge_inputs, ge_outputs);
  if (ret_rg != ge::GRAPH_SUCCESS) {
    MS_LOG(ERROR) << "Call GE RunGraphAsync Failed, ret is: " << ret_rg;
    return Status::FAILED;
  }

  auto ret_ss = aclrtSynchronizeStream(stream);
  if (ret_ss != RT_ERROR_NONE) {  // o for switch stream
    MS_LOG(ERROR) << "Call runtime rtStreamSynchronize error, ret[" << (ret_ss) << "]";
    return Status::FAILED;
  }

  for (auto &item_output : ge_outputs) {
    outputs->emplace_back(std::make_shared<ge::Tensor>(item_output));
  }

#endif
  (void)gettimeofday(&end_time, nullptr);
  const uint64_t kUSecondInSecond = 1000000;
  uint64_t cost = kUSecondInSecond * static_cast<uint64_t>(end_time.tv_sec - start_time.tv_sec);
  cost += static_cast<uint64_t>(end_time.tv_usec - start_time.tv_usec);
  MS_LOG(INFO) << "Call GE RunGraph Success in " << cost << " us, the GE outputs num is: " << outputs->size();

  return Status::SUCCESS;
}

Status GraphRunner::RunGraph(const RunOptions &options, const std::vector<MeTensorPtr> &inputs,
                             std::vector<MeTensorPtr> *const outputs) {
  std::vector<GeTensorPtr> ge_inputs;
  for (auto it : inputs) {
    MS_EXCEPTION_IF_NULL(it);
    MS_LOG(INFO) << "inputs tensor's data size is: " << (*it).DataSize();
    auto shape = (*it).shape();
    std::string shape_str;
    for (const auto &elem : shape) {
      shape_str += std::to_string(elem);
      shape_str += " ";
    }
    MS_LOG(INFO) << "inputs tensor's shape is: { " << shape_str << "}";

    auto ge_tensor_ptr = TransformUtil::ConvertTensor(it, kOpFormat_NCHW);
    if (ge_tensor_ptr != nullptr) {
      (void)ge_inputs.emplace_back(ge_tensor_ptr);
    } else {
      MS_LOG(INFO) << "Convert input Me tensor to Ge tensor failed. Abort this graph";
      return Status::FAILED;
    }
  }

  std::vector<GeTensorPtr> ge_outputs;
  Status ret;
  {
    // Release GIL before calling into (potentially long-running) C++ code
#ifndef ENABLE_LITE_ACL
    py::gil_scoped_release release;
#endif
    ret = RunGraph(options, ge_inputs, &ge_outputs);
  }
  if (ret != Status::SUCCESS) {
    return ret;
  } else {
    // convert GeTensor to MeTensor
    for (auto &it : ge_outputs) {
      auto tensor = TransformUtil::ConvertGeTensor(it);
      if (tensor != nullptr) {
        (void)outputs->emplace_back(tensor);
      }
    }
    MS_LOG(INFO) << "Return Me tensor outputs num is: " << outputs->size();
    return Status::SUCCESS;
  }
}
}  // namespace transform
}  // namespace mindspore
