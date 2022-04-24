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

#include <dlfcn.h>
#include <vector>
#include <map>
#include <string>
#include "runtime/device/transform_adapter.h"

namespace mindspore {
namespace transform_adapter {
static constexpr const char *kBackendLibFileName = "libmindspore_backend.so";
bool TransFormAdapter::init_ = false;

TransFormAdapter &TransFormAdapter::GetInstance() {
  static TransFormAdapter instance;
  instance.InitPlugin();
  return instance;
}

void TransFormAdapter::InitPlugin() {
  if (init_) {
    return;
  }
  void *handle = dlopen(kBackendLibFileName, RTLD_NOW);
  if (handle == nullptr) {
    MS_LOG(EXCEPTION) << "load error";
  }
  handle_ = handle;
  InitAllHandle();
  init_ = true;
}

/**=========utils.h=======*/
size_t TransFormAdapter::GetDataTypeSize(const MeDataType &type) {
  MS_EXCEPTION_IF_NULL(get_data_type_size_);
  return get_data_type_size_(type);
}

GeDataType TransFormAdapter::ConvertDataType(const MeDataType &type) {
  MS_EXCEPTION_IF_NULL(convert_data_type_);
  returrn convert_data_type_(type);
}

std::vector<MeTensorPtr> TransFormAdapter::ConvertGeTensors(const std::vector<GeTensorPtr> &ge_tensors,
                                                            const std::vector<ShapeVector> &request_dims) {
  MS_EXCEPTION_IF_NULL(convert_ge_tensors_);
  return convert_ge_tensors_(ge_tensors, request_dims);
}

std::vector<GeTensorPtr> TransFormAdapter::ConvertInputTensors(const std::vector<MeTensorPtr> &me_tensors,
                                                               const std::string &format) {
  MS_EXCEPTION_IF_NULL(convert_input_tensors_);
  return convert_input_tensors_(me_tensors, format);
}
/**=========df_graph_manger.h=======*/
void TransFormAdapter::ClearGraph() {
  MS_EXCEPTION_IF_NULL(clear_graph_);
  clear_graph_();
}

void TransFormAdapter::EraseAnfGraph() {
  MS_EXCEPTION(erase_anf_graph_);
  erase_anf_graph_();
}

void TransFormAdapter::DeleteGeSession() {
  MS_EXCEPTION_IF_NULL(delete_ge_session_);
  delete_ge_session_();
}

void TransFormAdapter::DeleteGraphRunner() {
  MS_EXCEPTION_IF_NULL(delete_graph_runner_);
  delete_graph_runner_();
}

std::shared_ptr<ge::Session> TransFormAdapter::GetGeSession() {
  MS_EXCEPTION_IF_NULL(get_ge_session_);
  return get_ge_session_();
}

DfGraphWrapperPtr TransFormAdapter::GetGraphByName(const std::string &name) {
  MS_EXCEPTION_IF_NULL(get_graph_by_name_);
  return get_graph_by_name_(name);
}

std::shared_ptr<GraphRunner> TransFormAdapter::GetGraphRunner() {
  MS_EXCEPTION_IF_NULL(get_graph_runner_);
  return get_graph_runner_();
}

void TransFormAdapter::SetAnfGraph(const std::string &name, const AnfGraphPtr &anf_graph_ptr) {
  MS_EXCEPTION(set_anf_graph_);
  set_anf_graph_(name, anf_graph_ptr);
}

void TransFormAdapter::SetGraphRunner(const std::shared_ptr<GraphRunner> &graph_runner_ptr) {
  MS_EXCEPTION_IF_NULL(set_graph_runner_);
  set_graph_runner_(graph_runner_ptr);
}

Status TransFormAdapter::AddGraph(const std::string &name, const DfGraphPtr &graph, const OptionMap &options = {}) {
  MS_EXCEPTION_IF_NULL(add_graph_);
  return add_graph_(name, graph, options);
}

void TransFormAdapter::SetGeSession(const int &sess_ptr) {
  MS_EXCEPTION_IF_NULL(set_ge_session_);
  set_ge_session_(sess_ptr);
}

/**=========df_graph_manger.h=======*/
// graph_builder
Status TransFormAdapter::BuildDatasetGraph(const DatasetGraphParam &param, const std::string &phase = "dataset") {
  MS_EXCEPTION_IF_NULL(build_dataset_graph_);
  return build_dataset_graph_(param, phase);
}

// graph_runner
std::shared_ptr<ge::Session> TransFormAdapter::NewSession(const SessionOptions &sess_options) {
  MS_EXCEPTION_IF_NULL(new_session_);
  return new_session_(sess_options);
}

std::shared_ptr<transform::GraphRunner> TransFormAdapter::GraphRunner(const GraphRunnerOptions &options) {
  MS_EXCEPTION_IF_NULL(graph_runner_);
  return graph_runner_(options);
}

mindspore::HashMap<std::string, std::shared_ptr<OpAdapterDesc>> &TransFormAdapter::get() {
  MS_EXCEPTION_IF_NULL(get_);
  return get_();
}

// convert
DfGraphPtr TransFormAdapter::GetInitGraph() {
  MS_EXCEPTION_IF_NULL(get_init_graph_);
  return get_init_graph_();
}

DfGraphPtr TransFormAdapter::GetComputeGraph() {
  MS_EXCEPTION_IF_NULL(get_compute_graph_);
  return get_compute_graph_();
}

DfGraphPtr TransFormAdapter::GetBroadcastGraph() {
  MS_EXCEPTION_IF_NULL(get_broadcast_graph_);
  return get_broadcast_graph_();
}

DfGraphConvertor &TransFormAdapter::BuildGraph() {
  MS_EXCEPTION_IF_NULL(build_graph_);
  return build_graph_();
}

DfGraphConvertor &TransFormAdapter::ConvertAllNode() {
  MS_EXCEPTION_IF_NULL(convert_all_node_);
  return convert_all_node_();
}

DfGraphPtr &TransFormAdapter::GetSaveCheckpointGraph() {
  MS_EXCEPTION_IF_NULL(get_save_checkpoint_);
  return get_save_checkpoint_();
}

DfGraphConvertor &TransFormAdapter::GenerateCheckpointGraph() {
  MS_EXCEPTION_IF_NULL(generate_checkpoint_graph_);
  return generate_checkpoint_graph_();
}
DfGraphConvertor &TransFormAdapter::InitParam(const TensorOrderMap &tensors) {
  MS_EXCEPTION_IF_NULL(init_param_);
  return init_param_(tensors);
}

DfGraphConvertor &TransFormAdapter::GenerateBroadcastGraph(const TensorOrderMap &tensors) {
  MS_EXCEPTION_IF_NULL(generate_broadcast_graph_);
  return generate_broadcast_graph_(tensors);
}

OpAdapterPtr TransFormAdapter::FindAdapter(const std::string &op_name, bool train = false) {
  MS_EXCEPTION_IF_NULL(find_adapter_);
  return find_adapter_(op_name, train);
}

void TransFormAdapter::InitAllHandle() {
  // utils
  get_data_type_size_ = DlsymFuncObj(GetDataTypeSize, handle_);
  convert_data_type_ = DlsymFuncObj(ConvertDataType, handle_);
  convert_ge_tensors_ = DlsymFuncObj(ConvertGeTensors, handle_);
  convert_input_tensors_ = DlsymFuncObj(ConvertInputTensors, handle_);
  // df_graph_manger
  clear_graph_ = DlsymFuncObj(ClearGraph, handle_);
  erase_anf_graph_ = DlsymFuncObj(EraseAnfGraph, handle_);
  delete_ge_session_ = DlsymFuncObj(DeleteGeSession, handle_);
  delete_graph_runner_ = DlsymFuncObj(DeleteGraphRunner, handle_);
  get_ge_session_ = DlsymFuncObj(GetGeSession, handle_);
  get_graph_by_name_ = DlsymFuncObj(GetGraphByName, handle_);
  get_graph_runner_ = DlsymFuncObj(GetGraphRunner, handle_);
  set_anf_graph_ = DlsymFuncObj(SetAnfGraph, handle_);
  set_graph_runner_ = DlsymFuncObj(SetGraphRunner, handle_);
  add_graph_ = DlsymFuncObj(AddGraph, handle_);
  set_ge_session_ = DlsymFuncObj(SetGeSession, handle_);
  // graph_builder
  build_dataset_graph_ = DlsymFuncObj(BuildDatasetGraph, handle_);
  // graph_runner
  new_session_ = DlsymFuncObj(NewSession, handle_);
  graph_runner_ = DlsymFuncObj(GraphRunner, handle_);
  // convert
  get_init_graph_ = DlsymFuncObj(GetInitGraph, handle_);
  get_compute_graph_ = DlsymFuncObj(GetComputeGraph, handle_);
  get_broadcast_graph_ = DlsymFuncObj(GetBroadcastGraph, handle_);
  build_graph_ = DlsymFuncObj(BuildGraph, handle_);
  convert_all_node_ = DlsymFuncObj(ConvertAllNode, handle_);
  get_save_checkpoint_ = DlsymFuncObj(GetSaveCheckpointGraph, handle_);
  generate_checkpoint_graph_ = DlsymFuncObj(GenerateCheckpointGraph, handle_);
  init_param_ = DlsymFuncObj(InitParam, handle_);
  generate_broadcast_graph_ = DlsymFuncObj(GenerateBroadcastGraph, handle_);
  find_adapter_ = DlsymFuncObj(FindAdapter, handle_);
  get_ = DlsymFuncObj(getFunObj, handle_);
}
}  // namespace transform_adapter
}  // namespace mindspore
