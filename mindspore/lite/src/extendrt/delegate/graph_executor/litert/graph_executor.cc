/**
 * Copyright 2019-2021 Huawei Technologies Co., Ltd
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

#include <vector>
#include <string>
#include <memory>
#include <map>

#include "tools/converter/converter.h"
#include "src/litert/lite_model.h"
#include "schema/inner/model_generated.h"
#include "include/errorcode.h"
#include "flatbuffers/flatbuffers.h"

#include "extendrt/delegate/graph_executor/litert/graph_executor.h"
#include "extendrt/delegate/graph_executor/factory.h"

namespace mindspore {
const char litert_provider[] = "litert";
bool LiteRTGraphExecutor::CompileGraph(const FuncGraphPtr &graph, const std::map<string, string> &compile_options) {
  auto converter = std::make_shared<mindspore::lite::ConverterImpl>();
  auto param = std::make_shared<ConverterPara>();
  param->fmk_type = converter::kFmkTypeMs;
  auto meta_graph_t = converter->TransferFuncGraph(param, std::const_pointer_cast<FuncGraph>(graph));
  if (meta_graph_t == nullptr) {
    MS_LOG(ERROR) << "meta_graph_t is nullptr";
    return false;
  }
  flatbuffers::FlatBufferBuilder builder(1024);
  auto offset = schema::MetaGraph::Pack(builder, meta_graph_t);
  builder.Finish(offset);
  schema::FinishMetaGraphBuffer(builder, offset);
  size_t data_size = builder.GetSize();
  uint8_t *buf = builder.GetBufferPointer();
  const schema::MetaGraph *meta_graph = schema::GetMetaGraph(buf); 
  int ret = lite_session_.LoadModelAndCompileByMetaGraph(meta_graph,kMindIR, data_size);
  if (ret != lite::RET_OK) {
    MS_LOG(ERROR) << "Load model by meta graph failed";
    return false;
  }
  return true;
}

bool LiteRTGraphExecutor::RunGraph(const FuncGraphPtr &graph, const std::vector<tensor::Tensor> &inputs,
                                   std::vector<tensor::Tensor> *outputs,
                                   const std::map<string, string> &compile_options) {
  int ret = lite_session_.RunGraph();
  if (ret != lite::RET_OK) {
    MS_LOG(ERROR) << "Run graph failed";
    return false;
  }
  return true;
}

static std::shared_ptr<device::GraphExecutor> LiteRTGraphExecutorCreator(
  const std::shared_ptr<mindspore::DelegateConfig> &config) {
  MS_EXCEPTION_IF_NULL(config);
  return std::make_shared<LiteRTGraphExecutor>(config->GetContext());
}

REG_GRAPH_EXECUTOR(kCPU, litert_provider, LiteRTGraphExecutorCreator);
}  // namespace mindspore
