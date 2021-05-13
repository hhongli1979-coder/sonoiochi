/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_PS_FUSED_DOWNLOAD_WEIGHTS_BY_KEYS_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_PS_FUSED_DOWNLOAD_WEIGHTS_BY_KEYS_KERNEL_H_

#include <vector>
#include <string>
#include <functional>
#include "backend/kernel_compiler/cpu/cpu_kernel.h"
#include "backend/kernel_compiler/cpu/cpu_kernel_factory.h"
#include "schema/fl_job_generated.h"
#include "ps/ps_context.h"
#include "ps/worker/worker.h"

namespace mindspore {
namespace kernel {
template <typename T>
class FusedDownloadWeightsByKeysKernel : public CPUKernel {
 public:
  FusedDownloadWeightsByKeysKernel()
      : server_num_(0), indices_({}), weight_full_names_({}), fl_iteration_(0), total_iteration_(0) {}
  ~FusedDownloadWeightsByKeysKernel() override = default;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &, const std::vector<AddressPtr> &) {
    MS_LOG(INFO) << "Launch FusedDownloadWeightsByKeysKernel.";
    if (inputs.size() != weight_full_names_.size()) {
      MS_LOG(EXCEPTION) << "Input number is " << inputs.size() << ", but FusedDownloadWeightsByKeysKernel needs "
                        << weight_full_names_.size() << " weights as inputs.";
      return false;
    }

    std::shared_ptr<ps::FBBuilder> fbb = std::make_shared<ps::FBBuilder>();
    MS_EXCEPTION_IF_NULL(fbb);

    total_iteration_++;
    // The worker has to train kWorkerTrainStepNum standalone iterations before it communicates with server.
    if (total_iteration_ % ps::kWorkerTrainStepNum != ps::kTrainBeginStepNum) {
      return true;
    }

    fl_iteration_++;
    if (fl_iteration_ > ps::PSContext::instance()->fl_iteration_num()) {
      MS_LOG(INFO) << ps::PSContext::instance()->fl_iteration_num() << " iterations are completed.";
      fl_iteration_ = 1;
    }

    if (!BuildDownloadWeightsByKeysReq(fbb)) {
      MS_LOG(EXCEPTION) << "Building request for FusedDownloadWeightsByKeys failed.";
      return false;
    }

    std::shared_ptr<std::vector<unsigned char>> download_weights_by_keys_rsp_msg = nullptr;
    const schema::ResponseDownloadWeightsByKeys *download_weights_by_keys_rsp = nullptr;
    int retcode = schema::ResponseCode_SucNotReady;
    while (retcode == schema::ResponseCode_SucNotReady) {
      if (!ps::worker::Worker::GetInstance().SendToServer(0, fbb->GetBufferPointer(), fbb->GetSize(),
                                                          ps::core::TcpUserCommand::kDownloadWeightsByKeys,
                                                          &download_weights_by_keys_rsp_msg)) {
        MS_LOG(EXCEPTION) << "Sending request for FusedDownloadWeightsByKeys to server 0 failed.";
        return false;
      }
      MS_EXCEPTION_IF_NULL(download_weights_by_keys_rsp_msg);

      download_weights_by_keys_rsp =
        flatbuffers::GetRoot<schema::ResponseDownloadWeightsByKeys>(download_weights_by_keys_rsp_msg->data());
      retcode = download_weights_by_keys_rsp->retcode();
      if (retcode == schema::ResponseCode_SucNotReady) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        continue;
      } else if (retcode != schema::ResponseCode_SUCCEED) {
        MS_LOG(EXCEPTION) << "FusedDownloadWeightsByKeys failed. Server return code: "
                          << download_weights_by_keys_rsp->retcode()
                          << ", reason: " << download_weights_by_keys_rsp->reason()->str();
        return false;
      } else {
        MS_LOG(DEBUG) << "FusedDownloadWeightsByKeys succeed.";
      }
    }

    auto feature_map = ParseFeatureMap(download_weights_by_keys_rsp);
    for (size_t i = 0; i < weight_full_names_.size(); i++) {
      const std::string &weight_name = weight_full_names_[i];
      if (feature_map.count(weight_name) == 0) {
        MS_LOG(EXCEPTION) << "The weights for " << weight_name << " is not downloaded from server.";
        return false;
      }
      int ret =
        memcpy_s(inputs[i]->addr, inputs[i]->size, feature_map[weight_name].addr, feature_map[weight_name].size);
      if (ret != 0) {
        MS_LOG(EXCEPTION) << "memcpy_s error, errorno(" << ret << ")";
        return false;
      }
    }

    MS_LOG(INFO) << "Getting weights for " << weight_full_names_ << " succeed.";
    return true;
  }

  void Init(const CNodePtr &kernel_node) {
    MS_EXCEPTION_IF_NULL(kernel_node);
    size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
    for (size_t i = 0; i < input_num; i++) {
      auto weight_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, i);
      size_t weight_size_ = std::accumulate(weight_shape.begin(), weight_shape.end(), sizeof(T), std::multiplies<T>());
      input_size_list_.push_back(weight_size_);
    }

    server_num_ = ps::PSContext::instance()->server_num();
    indices_ = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(kernel_node, kAttrIndex);
    weight_full_names_ = AnfAlgo::GetNodeAttr<std::vector<std::string>>(kernel_node, kAttrPsKey);
    MS_LOG(INFO) << "Weight full name as key " << weight_full_names_ << ", key index is " << indices_
                 << ", server number is " << server_num_;
    if (server_num_ == 0 || weight_full_names_.empty() || indices_.empty()) {
      MS_LOG(EXCEPTION)
        << "Attributes of FusedDownloadWeightsByKeysKernel are invalid: server number is 0 or weight_full_names_ is "
           "empty or indices_ is UINT32_MAX.";
      return;
    }

    size_t output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
    for (size_t i = 0; i < output_num; i++) {
      output_size_list_.push_back(sizeof(size_t));
    }
    return;
  }

  void InitKernel(const CNodePtr &kernel_node) { return; }

 protected:
  void InitSizeLists() { return; }

 private:
  bool BuildDownloadWeightsByKeysReq(std::shared_ptr<ps::FBBuilder> fbb) {
    MS_EXCEPTION_IF_NULL(fbb);
    std::vector<flatbuffers::Offset<flatbuffers::String>> fbs_weight_names;
    for (const std::string &weight_name : weight_full_names_) {
      auto fbs_weight_name = fbb->CreateString(weight_name);
      fbs_weight_names.push_back(fbs_weight_name);
    }
    auto fbs_weight_names_vector = fbb->CreateVector(fbs_weight_names);

    schema::RequestDownloadWeightsByKeysBuilder req_download_weights_by_keys_builder(*(fbb.get()));
    req_download_weights_by_keys_builder.add_iteration(fl_iteration_);
    req_download_weights_by_keys_builder.add_weight_names(fbs_weight_names_vector);
    auto req_download_weights_by_keys = req_download_weights_by_keys_builder.Finish();
    fbb->Finish(req_download_weights_by_keys);
    return true;
  }

  std::map<std::string, Address> ParseFeatureMap(
    const schema::ResponseDownloadWeightsByKeys *download_weights_by_keys_rsp) {
    MS_EXCEPTION_IF_NULL(download_weights_by_keys_rsp);
    auto fbs_feature_map = download_weights_by_keys_rsp->feature_map();
    if (fbs_feature_map->size() != weight_full_names_.size()) {
      MS_LOG(EXCEPTION) << "FusedDownloadWeightsByKeysKernel should get" << weight_full_names_.size()
                        << " weights, but got " << fbs_feature_map->size() << " weights.";
      return {};
    }

    std::map<std::string, Address> feature_map;
    for (size_t i = 0; i < fbs_feature_map->size(); i++) {
      std::string weight_full_name = fbs_feature_map->Get(i)->weight_fullname()->str();
      float *weight_data = const_cast<float *>(fbs_feature_map->Get(i)->data()->data());
      size_t weight_size = fbs_feature_map->Get(i)->data()->size() * sizeof(float);
      feature_map[weight_full_name] = {weight_data, weight_size};
    }
    return feature_map;
  }

  uint32_t server_num_;
  std::vector<int64_t> indices_;
  std::vector<std::string> weight_full_names_;
  uint64_t fl_iteration_;
  uint64_t total_iteration_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_PS_FUSED_DOWNLOAD_WEIGHTS_BY_KEYS_KERNEL_H_
