/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "transform/graph_ir/transform_wrapper.h"

extern "C" {
// utils
GeDataType ConvertDataType(const MeDataType &type) {
  return mindspore::transform::TransformUtil::ConvertDataType(type);
}

std::vector<MeTensorPtr> ConvertGeTensors(const std::vector<GeTensorPtr> &ge_tensors,
                                          const std::vector<ShapeVector> &request_dims) {
  return mindspore::transform::TransformUtil::ConvertGeTensor(ge_tensors, request_dims);
}

std::vector<GeTensorPtr> ConvertInputTensors(const std::vector<MeTensorPtr> &me_tensors, const std::string &format) {
  return mindspore::transform::TransformUtil::ConvertInputTensors(me_tensors, format);
}

size_t GetDataTypeSize(const MeDataType &type) { return mindspore::transform::TransformUtil::GetDataTypeSize(type); }

// df_graph_manger
std::shared_ptr<ge::Session> GetGeSession() {
  return mindspore::transform::DfGraphManager::GetInstance().GetGeSession();
}

void SetGeSession(const std::shared_ptr<ge::Session> &sess_ptr) {
  mindspore::transform::DfGraphManager::GetInstance().SetGeSession(sess_ptr);
}

std::shared_ptr<transform::GraphRunner> GetGraphRunner() {
  return mindspore::transform::DfGraphManager::GetInstance().GetGraphRunner();
}

DfGraphWrapperPtr GetGraphByName(const std::string &name) {
  return mindspore::transform::DfGraphManager::GetInstance().GetGraphByName(name);
}

void SetAnfGraph(const std::string &name, const AnfGraphPtr &anf_graph_ptr) {
  mindspore::transform::DfGraphManager::GetInstance().SetAnfGraph(name, anf_graph_ptr);
}

void SetGraphRunner(const std::shared_ptr<transform::GraphRunner> &graph_runner_ptr) {
  mindspore::transform::DfGraphManager::GetInstance().SetGraphRunner(graph_runner_ptr);
}

void ClearGraph() { mindspore::transform::DfGraphManager::GetInstance().ClearGraph(); }

void EraseAnfGraph() { mindspore::transform::DfGraphManager::GetInstance().EraseAnfGraph(); }

void DeleteGeSession() { mindspore::transform::DfGraphManager::GetInstance().DeleteGeSession(); }

Status AddGraph(const std::string &name, const DfGraphPtr &graph, const OptionMap &options = {}) {
  return mindspore::transform::DfGraphManager::GetInstance().AddGraph(name, graph, options);
}

void DeleteGraphRunner() { mindspore::transform::DfGraphManager::GetInstance().DeleteGraphRunner(); }

// graph_builder
Status BuildDatasetGraph(const DatasetGraphParam &param, const std::string &phase = "dataset") {
  return mindspore::transform::BuildDatasetGraph(param, phase);
}

// graph_runner
std::shared_ptr<ge::Session> NewSession(const SessionOptions &sess_options) {
  return mindspore::transform::GraphRunner::NewSession(sess_options);
}

std::shared_ptr<transform::GraphRunner> GraphRunner(const transform::GraphRunnerOptions &options) {
  auto graph_runner = std::make_shared<transform::GraphRunner>(options);
  return graph_runner;
}

//
mindspore::HashMap<std::string, std::shared_ptr<OpAdapterDesc>> &get() {
  return mindspore::transform::OpAdapterMap::get();
}

// convert
DfGraphConvertor &InitParam(const TensorOrderMap &tensors) {
  return mindspore::transform::DfGraphConvertor::InitParam(tensors);
}

DfGraphConvertor &GenerateCheckpointGraph() {
  return mindspore::transform::DfGraphConvertor::GenerateCheckpointGraph();
}

OpAdapterPtr FindAdapter(const std::string &op_name, bool train = false) {
  return mindspore::transform::DfGraphConvertor::FindAdapter(op_name, train);
}

DfGraphConvertor &GenerateBroadcastGraph(const TensorOrderMap &tensors) {
  return mindspore::transform::DfGraphConvertor::GenerateBroadcastGraph(tensors);
}

DfGraphPtr GetInitGraph() { return mindspore::transform::DfGraphConvertor::GetInitGraph(); }

DfGraphConvertor &BuildGraph() { return mindspore::transform::DfGraphConvertor::BuildGraph(); }

DfGraphPtr GetComputeGraph() { return mindspore::transform::DfGraphConvertor::GetComputeGraph(); }

DfGraphPtr GetBroadcastGraph() { return mindspore::transform::DfGraphConvertor::GetBroadcastGraph(); }

DfGraphConvertor &ConvertAllNode() { return mindspore::transform::DfGraphConvertor::ConvertAllNode(); }

DfGraphPtr &GetSaveCheckpointGraph() { return mindspore::transform::DfGraphConvertor::GetSaveCheckpointGraph(); }
}
