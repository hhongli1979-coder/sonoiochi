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

#ifndef MINDSPORE_CCSRC_BACKEND_OPTITIMIZER_TRT_CONVERTER_H_
#define MINDSPORE_CCSRC_BACKEND_OPTITIMIZER_TRT_CONVERTER_H_

#include <unordered_map>
#include <NvInfer.h>
#include "base/base.h"
#include "ir/anf.h"
#include "backend/session/anf_runtime_algorithm.h"
#include "backend/optimizer/trt_pass/layer_input.h"

namespace mindspore::opt {
class TrtConverter : public std::enable_shared_from_this<TrtConverter> {
 public:
  TrtConverter(FuncGraphPtr fg) : func_graph_(fg), batch_size_(1), workspace_size_(2 << 30) {}
  ~TrtConverter() = default;

  bool Init();
  bool Parser();
  bool Serialize(std::string *model);
  bool RecordLayerOutput(const AnfNodePtr &node, const std::vector<LayerInput> &inputs);
  bool GetLayerInput(const AnfNodePtr &node, std::vector<LayerInput> *inputs);
  std::vector<AnfNodePtr> GetGraphInputs();
  std::shared_ptr<nvinfer1::INetworkDefinition> network() { return network_; }

 private:
  bool InitInputTable();
  bool InitValueNodeTable();

  FuncGraphPtr func_graph_;
  uint32_t batch_size_;
  uint32_t workspace_size_;
  std::shared_ptr<nvinfer1::IBuilder> builder_;
  std::shared_ptr<nvinfer1::INetworkDefinition> network_;
  std::shared_ptr<nvinfer1::IBuilderConfig> config_;
  std::shared_ptr<nvinfer1::ICudaEngine> engine_;

  // cache (Anfnode + output_index <--> ILayer output) map
  std::unordered_map<AnfNodePtr, std::unordered_map<size_t, LayerInput>> output_map_;
};

using TrtConverterPtr = std::shared_ptr<TrtConverter>;

}  // namespace mindspore::opt

#endif  // MINDSPORE_CCSRC_BACKEND_OPTITIMIZER_TRT_CONVERTER_H_
