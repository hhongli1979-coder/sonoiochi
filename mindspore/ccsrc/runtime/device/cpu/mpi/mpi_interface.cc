/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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
#ifdef ENABLE_MPI
#include "runtime/device/cpu/mpi/mpi_interface.h"
#include <dlfcn.h>
#include <vector>
#include <string>
#include "utils/log_adapter.h"
#include "pybind_api/api_register.h"

namespace mindspore {
namespace device {
namespace cpu {
namespace {
constexpr auto kMpiPluginName = "libmpi_adapter.so";
}

MpiInterface &MpiInterface::GetInstance() {
  static MpiInterface instance{};
  return instance;
}

MpiInterface::MpiInterface() {
  if (plugin_handle_ != nullptr) {
    return;
  }

  plugin_handle_ = dlopen(kMpiPluginName, RTLD_NOW | RTLD_LOCAL);
  if (plugin_handle_ == nullptr) {
    MS_LOG(EXCEPTION) << "Dlopen " << kMpiPluginName << " failed, result = " << GetDlErrorMsg();
  }
  mpi_init_fun_obj_ = DlsymFuncObj(MPIInit, plugin_handle_);
  get_mpi_rank_id_fun_obj_ = DlsymFuncObj(GetMPIRankId, plugin_handle_);
  get_mpi_rank_size_fun_obj_ = DlsymFuncObj(GetMPIRankSize, plugin_handle_);
  mpi_reduce_scatter_fun_obj_ = DlsymFuncObj(MPIReduceScatter, plugin_handle_);
  mpi_reduce_scatter_overwrite_input_fun_obj_ = DlsymFuncObj(MPIReduceScatterOverwriteInput, plugin_handle_);
  mpi_allgather_fun_obj_ = DlsymFuncObj(MPIAllGather, plugin_handle_);
  mpi_allreduce_fun_obj_ = DlsymFuncObj(MPIAllReduce, plugin_handle_);
}

MpiInterface::~MpiInterface() {
  if (plugin_handle_ == nullptr) {
    return;
  }

  mpi_init_fun_obj_ = nullptr;
  get_mpi_rank_id_fun_obj_ = nullptr;
  get_mpi_rank_size_fun_obj_ = nullptr;
  mpi_reduce_scatter_fun_obj_ = nullptr;
  mpi_reduce_scatter_overwrite_input_fun_obj_ = nullptr;
  mpi_allgather_fun_obj_ = nullptr;
  mpi_allreduce_fun_obj_ = nullptr;

  (void)dlclose(plugin_handle_);
  plugin_handle_ = nullptr;
}

void MpiInterface::MPIInit() {
  MS_EXCEPTION_IF_NULL(mpi_init_fun_obj_);
  (void)mpi_init_fun_obj_();
}

int MpiInterface::GetMPIRankId() {
  MS_EXCEPTION_IF_NULL(get_mpi_rank_id_fun_obj_);
  return get_mpi_rank_id_fun_obj_();
}

int MpiInterface::GetMPIRankSize() {
  MS_EXCEPTION_IF_NULL(get_mpi_rank_size_fun_obj_);
  return get_mpi_rank_size_fun_obj_();
}

bool MpiInterface::MPIReduceScatter(const float *input, float *output, const std::vector<int> &ranks_group,
                                    size_t data_num, const std::string &op_type) {
  MS_EXCEPTION_IF_NULL(mpi_reduce_scatter_fun_obj_);
  return mpi_reduce_scatter_fun_obj_(input, output, ranks_group, data_num, op_type);
}

bool MpiInterface::MPIReduceScatterOverwriteInput(float *input, const std::vector<int> &ranks_group, size_t in_data_num,
                                                  size_t output_size, const std::string &op_type, float *output) {
  MS_EXCEPTION_IF_NULL(mpi_reduce_scatter_overwrite_input_fun_obj_);
  return mpi_reduce_scatter_overwrite_input_fun_obj_(input, ranks_group, in_data_num, output_size, op_type, output);
}

bool MpiInterface::MPIAllGather(const float *input, float *output, const std::vector<int> &ranks_group,
                                size_t data_num) {
  MS_EXCEPTION_IF_NULL(mpi_allgather_fun_obj_);
  return mpi_allgather_fun_obj_(input, output, ranks_group, data_num);
}

bool MpiInterface::MPIAllReduce(const void *input, void *output, const std::string &ranks_group, size_t data_num,
                                const std::string &data_type, const std::string &op_type) {
  MS_EXCEPTION_IF_NULL(mpi_allreduce_fun_obj_);
  return mpi_allreduce_fun_obj_(input, output, ranks_group, data_num, data_type, op_type);
}
}  // namespace cpu
}  // namespace device

REGISTER_PYBIND_DEFINE(
  _c_expression, ([](py::module *const m) {
    auto m_sub = m->def_submodule("_cpu_mpi", "mpi adapter for cpu backend.");
    (void)m_sub.def(
      "get_rank_id", []() { return device::cpu::MpiInterface::GetInstance().GetMPIRankId(); }, "get rank id");
    (void)m_sub.def(
      "get_rank_size", []() { return device::cpu::MpiInterface::GetInstance().GetMPIRankSize(); }, "get rank size");
    (void)m_sub.def(
      "init_mpi", []() { return device::cpu::MpiInterface::GetInstance().MPIInit(); }, "get rank size");
  }));
}  // namespace mindspore
#endif  // ENABLE_MPI
