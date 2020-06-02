/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_KERNEL_AKG_AKGKERNELBUILD_H_
#define MINDSPORE_CCSRC_KERNEL_AKG_AKGKERNELBUILD_H_
#include <unordered_map>
#include <string>
#include <vector>
#include <memory>
#include <map>
#include <utility>
#include "kernel/kernel.h"
#include "ir/dtype.h"
#include <nlohmann/json.hpp>
#include "kernel/common_utils.h"
#include "kernel/oplib/oplib.h"

namespace mindspore {
namespace kernel {
class AkgKernelBuild {
 public:
  AkgKernelBuild() {
    input_tensor_idx_ = {};
    output_tensor_idx_ = 0;
  }

  ~AkgKernelBuild() = default;

  bool CollectJson(const AnfNodePtr &anf_node);
  bool CollectFusedJson(const std::vector<AnfNodePtr> &anf_nodes, const std::vector<AnfNodePtr> &input_list,
                        const std::vector<AnfNodePtr> &output_list);
  std::string GetProcessor(const AnfNodePtr &anf_node) const;
  std::string json_name() const { return json_name_; }
  std::string kernel_json() const { return kernel_json_; }
  const std::vector<size_t> &input_size_list() const { return input_size_list_; }
  const std::vector<size_t> &output_size_list() const { return output_size_list_; }

 private:
  bool CreateInputDescJson(const AnfNodePtr &anf_node, nlohmann::json *const inputs_json);
  bool CreateOutputDescJson(const AnfNodePtr &anf_node, nlohmann::json *const outputs_json);
  bool CreateAttrDescJson(const AnfNodePtr &anf_node, const std::string &op_name,
                          const std::shared_ptr<OpInfo> &op_info, nlohmann::json *const attrs_json);
  bool GenerateSingleKernelJson(const AnfNodePtr &anf_node, const std::string &op_name,
                                nlohmann::json *const node_json);
  int GetOpCntInc();
  size_t GetInputTensorIdxInc(const AnfNodePtr &anf_node, size_t input_idx);
  size_t GetOutputTensorIdxInc();
  static int op_cnt_;
  // lock for variable fusionOpCnt in singleton mode
  static std::mutex op_cnt_mtx_;
  std::unordered_map<AnfNodePtr, size_t> input_tensor_idx_;
  size_t output_tensor_idx_;
  std::string json_name_;
  std::string json_info_;
  std::string kernel_json_;
  std::vector<size_t> input_size_list_;
  std::vector<size_t> output_size_list_;
};
bool AkgOpParallelBuild(const std::vector<std::pair<AkgKernelBuild, AnfNodePtr>> &akb_args);

std::shared_ptr<void> GetCompileObj(const std::string& file_name);

}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_KERNEL_AKG_AKGKERNELBUILD_H_
