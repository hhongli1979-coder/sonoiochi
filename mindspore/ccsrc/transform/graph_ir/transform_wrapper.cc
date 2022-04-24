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
mindspore::transform::GeDataType ConvertDataType(const mindspore::transform::MeDataType &type) {
  return mindspore::transform::TransformUtil::ConvertDataType(type);
}

void ConvertGeTensors(const std::vector<mindspore::transform::GeTensorPtr> &ge_tensors,
                      const std::vector<ShapeVector> &request_dims,
                      std::vector<mindspore::transform::MeTensorPtr> *me_tensors) {
  auto tensors = mindspore::transform::TransformUtil::ConvertGeTensor(ge_tensors, request_dims);
  *me_tensors = tensors;
}

void ConvertInputTensors(const std::vector<mindspore::transform::MeTensorPtr> &me_tensors, const std::string &format,
                         std::vector<mindspore::transform::GeTensorPtr> *ge_tensors) {
  auto tensors = mindspore::transform::TransformUtil::ConvertInputTensors(me_tensors, format);
  *ge_tensors = tensors;
}

size_t GetDataTypeSize(const mindspore::transform::MeDataType &type) {
  return mindspore::transform::TransformUtil::GetDataTypeSize(type);
}

// df_graph_manger
void GetGeSession(GeSessionPtr *session) {
  auto ge_session = mindspore::transform::DfGraphManager::GetInstance().GetGeSession();
  *session = ge_session;
}

void SetGeSession(const std::shared_ptr<ge::Session> &sess_ptr) {
  mindspore::transform::DfGraphManager::GetInstance().SetGeSession(sess_ptr);
}

void GetGraphRunner(mindspore::transform::GrapgRunnerPtr *runner) {
  auto graph_runner = mindspore::transform::DfGraphManager::GetInstance().GetGraphRunner();
  *runner = graph_runner;
}

void GetGraphByName(const std::string &name, mindspore::transform::DfGraphWrapperPtr *df_graph) {
  auto df_graph_wrap = mindspore::transform::DfGraphManager::GetInstance().GetGraphByName(name);
  *df_graph = df_graph_wrap;
}

void SetAnfGraph(const std::string &name, const mindspore::transform::AnfGraphPtr &anf_graph_ptr) {
  mindspore::transform::DfGraphManager::GetInstance().SetAnfGraph(name, anf_graph_ptr);
}

void SetGraphRunner(const std::shared_ptr<mindspore::transform::GraphRunner> &graph_runner_ptr) {
  mindspore::transform::DfGraphManager::GetInstance().SetGraphRunner(graph_runner_ptr);
}

void ClearGraph() { mindspore::transform::DfGraphManager::GetInstance().ClearGraph(); }

void EraseAnfGraph() { mindspore::transform::DfGraphManager::GetInstance().EraseAnfGraph(); }

void DeleteGeSession() { mindspore::transform::DfGraphManager::GetInstance().DeleteGeSession(); }

mindspore::transform::Status AddGraph(const std::string &name, const mindspore::transform::DfGraphPtr &graph,
                                      const mindspore::transform::OptionMap &options = {}) {
  return mindspore::transform::DfGraphManager::GetInstance().AddGraph(name, graph, options);
}

void DeleteGraphRunner() { mindspore::transform::DfGraphManager::GetInstance().DeleteGraphRunner(); }

// graph_builder
mindspore::transform::Status BuildDatasetGraph(const mindspore::DatasetGraphParam &param,
                                               const std::string &phase = "dataset") {
  return mindspore::transform::BuildDatasetGraph(param, phase);
}

// graph_runner
void NewSession(const mindspore::transform::SessionOptions &sess_options,
                mindspore::transform::GeSessionPtr *ge_session) {
  auto session = mindspore::transform::GraphRunner::NewSession(sess_options);
  *ge_session = session;
}

std::shared_ptr<mindspore::transform::GraphRunner> GraphRunner(const mindspore::transform::GraphRunnerOptions &options,
                                                               mindspore::transform::GrapgRunnerPtr *runner) {
  auto graph_runner = std::make_shared<mindspore::transform::GraphRunner>(options);
  *runner = graph_runner;
}

//
mindspore::HashMap<std::string, std::shared_ptr<mindspore::transform::OpAdapterDesc>> get(
  mindspore::HashMap<std::string, std::shared_ptr<mindspore::transform::OpAdapterDesc>> *adapter_map) {
  auto map = mindspore::transform::OpAdapterMap::get();
  *adapter_map = map;
}

// convert
void InitParam(const mindspore::transform::TensorOrderMap &tensors) {
  mindspore::transform::DfGraphConvertor::InitParam(tensors);
}

void GenerateCheckpointGraph(mindspore::transform::DfGraphPtr *df_graph) {
  auto graph = mindspore::transform::DfGraphConvertor::GenerateCheckpointGraph();
  *df_graph = graph;
}

void FindAdapter(const std::string &op_name, mindspore::transform::OpAdapterPtr *adapter, bool train = false) {
  auto op_adapter = mindspore::transform::DfGraphConvertor::FindAdapter(op_name, train);
  *adapter = op_adapter;
}

void GenerateBroadcastGraph(const mindspore::transform::TensorOrderMap &tensors) {
  mindspore::transform::DfGraphConvertor::GenerateBroadcastGraph(tensors);
}

void GetInitGraph(mindspore::transform::DfGraphPtr *df_graph) {
  auto graph = mindspore::transform::DfGraphConvertor::GetInitGraph();
  *df_graph = graph;
}

void BuildGraph(mindspore::transform::DfGraphPtr *df_graph) {
  auto graph = mindspore::transform::DfGraphConvertor::BuildGraph();
  *df_graph = graph;
}

void GetComputeGraph(mindspore::transform::DfGraphPtr *df_graph) {
  auto graph = mindspore::transform::DfGraphConvertor::GetComputeGraph();
  *df_graph = graph;
}

void GetBroadcastGraph(mindspore::transform::DfGraphPtr *df_graph) {
  auto graph = mindspore::transform::DfGraphConvertor::GetBroadcastGraph();
  *df_graph = graph;
}

void ConvertAllNode(mindspore::transform::DfGraphPtr *df_graph) {
  auto graph = mindspore::transform::DfGraphConvertor::ConvertAllNode();
  *df_graph = graph;
}

void GetSaveCheckpointGraph(mindspore::transform::DfGraphPtr *df_graph) {
  auto graph = mindspore::transform::DfGraphConvertor::GetSaveCheckpointGraph();
  *df_graph = graph;
}
}
