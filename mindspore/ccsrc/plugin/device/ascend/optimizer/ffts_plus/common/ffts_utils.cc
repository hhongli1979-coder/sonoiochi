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

#include "plugin/device/ascend/optimizer/ffts_plus/common/ffts_utils.h"
#include <string>
#include <vector>
#include <utility>
#include <optional>
#include <nlohmann/json.hpp>
#include <dlfcn.h>
#include <sys/stat.h>
#include "include/common/utils/utils.h"
#include "include/common/utils/anfalgo.h"
#include "backend/common/session/anf_runtime_algorithm.h"

namespace mindspore {
namespace opt {
namespace {
constexpr auto kEnvMsCustomGraphTilingLibPath = "MS_CUSTOM_GRAPH_TILING_LIB_PATH";

bool CheckDirPath(char *dir_path) {
  if (dir_path == nullptr) {
    return false;
  }

  struct stat statbuf;
  if (lstat(dir_path, &statbuf)) {
    return false;
  }
  return S_ISDIR(statbuf.st_mode);
}
}  // namespace

void from_json(const nlohmann::json &json, OpCut &value) {
  json.at("split_cut_index").get_to(value.split_cut_index);
  json.at("reduce_cut_index").get_to(value.reduce_cut_index);
  json.at("cut_id").get_to(value.cut_id);
}

void to_json(nlohmann::json &json, const OpCut &value) {
  json = nlohmann::json{
    {"split_cut_index", value.split_cut_index}, {"reduce_cut_index", value.reduce_cut_index}, {"cut_id", value.cut_id}};
}

void from_json(const nlohmann::json &json, ThreadSliceInfo &value) {
  json.at("thread_mode").get_to(value.thread_mode);
  json.at("thread_scope_id").get_to(value.thread_scope_id);
  json.at("is_first_node").get_to(value.is_first_node);
  json.at("is_last_node").get_to(value.is_last_node);
  json.at("orig_node").get_to(value.orig_node);
  json.at("slice_num").get_to(value.slice_num);
  json.at("window_size").get_to(value.window_size);
  json.at("slice_id").get_to(value.slice_id);
  json.at("cut_type").get_to(value.cut_type);
  json.at("orig_input_shapes").get_to(value.orig_input_shapes);
  json.at("orig_output_shapes").get_to(value.orig_output_shapes);
  json.at("input_shapes").get_to(value.input_shapes);
  json.at("output_shapes").get_to(value.output_shapes);
  json.at("input_tensor_slices").get_to(value.input_tensor_slices);
  json.at("output_tensor_slices").get_to(value.output_tensor_slices);
  json.at("dependencies").get_to(value.dependencies);
}

void to_json(nlohmann::json &json, const ThreadSliceInfo &value) {
  json = nlohmann::json{{"thread_mode", value.thread_mode},
                        {"thread_scope_id", value.thread_scope_id},
                        {"is_first_node", value.is_first_node},
                        {"is_last_node", value.is_last_node},
                        {"orig_node", value.orig_node},
                        {"slice_num", value.slice_num},
                        {"window_size", value.window_size},
                        {"slice_id", value.slice_id},
                        {"cut_type", value.cut_type},
                        {"orig_input_shapes", value.orig_input_shapes},
                        {"orig_output_shapes", value.orig_output_shapes},
                        {"input_shapes", value.input_shapes},
                        {"output_shapes", value.output_shapes},
                        {"input_tensor_slices", value.input_tensor_slices},
                        {"output_tensor_slices", value.output_tensor_slices},
                        {"dependencies", value.dependencies}};
}

std::string ThreadSliceInfoDebugString(const ThreadSliceInfo &slice_info) {
  nlohmann::json slice_info_json = slice_info;
  return slice_info_json.dump();
}

void SetThreadSliceInfoToNode(const AnfNodePtr &node, const ThreadSliceInfo &slice_info) {
  nlohmann::json slice_info_json = slice_info;
  common::AnfAlgo::SetNodeAttr(kAttrSgtJsonInfo, MakeValue(slice_info_json.dump()), node);
}

bool GetThreadSliceInfoFromNode(const AnfNodePtr &node, ThreadSliceInfo *slice_info) {
  MS_EXCEPTION_IF_NULL(slice_info);
  if (!node->isa<CNode>() || !common::AnfAlgo::HasNodeAttr(kAttrSgtJsonInfo, node->cast<CNodePtr>())) {
    MS_LOG(INFO) << "Can not get sgt_json_info attr from node[" << node->fullname_with_scope() << "].";
    return false;
  }
  auto slice_info_str = common::AnfAlgo::GetNodeAttr<std::string>(node, kAttrSgtJsonInfo);
  try {
    nlohmann::json slice_info_json = nlohmann::json::parse(slice_info_str);
    slice_info_json.get_to(*slice_info);
  } catch (...) {
    MS_LOG(WARNING) << "Parse sgt json info failed, please check the sgt_json_info attr of node["
                    << node->fullname_with_scope() << "].";
    return false;
  }
  return true;
}

bool GetThreadScopeIdFromNode(const AnfNodePtr &node, uint32_t *thread_scope_id) {
  MS_EXCEPTION_IF_NULL(node);
  MS_EXCEPTION_IF_NULL(thread_scope_id);
  auto cnode = node->cast<CNodePtr>();
  if (cnode == nullptr || !common::AnfAlgo::HasNodeAttr(kAttrThreadScopeId, cnode)) {
    return false;
  }
  *thread_scope_id = common::AnfAlgo::GetNodeAttr<uint32_t>(cnode, kAttrThreadScopeId);
  return true;
}

void GetNodesBuildInfo(const AnfNodePtrList &nodes, std::vector<std::string> *formats,
                       std::vector<TypeId> *device_types, std::vector<std::string> *reshape_types) {
  MS_EXCEPTION_IF_NULL(formats);
  MS_EXCEPTION_IF_NULL(device_types);
  MS_EXCEPTION_IF_NULL(reshape_types);

  for (const auto &node : nodes) {
    MS_EXCEPTION_IF_NULL(node);
    auto node_with_idx = common::AnfAlgo::VisitKernel(node, 0);
    auto build_info = AnfAlgo::GetSelectKernelBuildInfo(node_with_idx.first);
    MS_EXCEPTION_IF_NULL(build_info);
    formats->push_back(build_info->GetOutputFormat(node_with_idx.second));
    device_types->push_back(build_info->GetOutputDeviceType(node_with_idx.second));
    reshape_types->push_back(build_info->GetOutputReshapeType(node_with_idx.second));
  }
}

AnfNodePtr CopyPrimNodeWithAttrs(const CNodePtr &node) {
  auto prim = GetCNodePrimitive(node);
  auto new_prim = std::make_shared<Primitive>(prim->name());
  new_prim->SetAttrs(prim->attrs());
  return NewValueNode(new_prim);
}

std::optional<std::string> GetDefaultLibDirPath() {
  Dl_info dl_info;
  if (dladdr(reinterpret_cast<void *>(GetDefaultLibDirPath), &dl_info) == 0) {
    MS_LOG(INFO) << "Get dladdr failed, skip.";
    return std::nullopt;
  }
  std::string backend_so_path(dl_info.dli_fname);

  auto pos = backend_so_path.find_last_of('/');
  if (backend_so_path.empty() || pos == std::string::npos) {
    MS_LOG(INFO) << "Current path `" << backend_so_path << "` is invalid.";
    return std::nullopt;
  }
  auto default_lib_path = backend_so_path.find("mindspore/python/mindspore") == std::string::npos
                            ? backend_so_path.substr(0, pos) + "/../config/graph_tiling_lib"
                            : backend_so_path.substr(0, pos) + "/../../../../config/graph_tiling_lib";
  if (default_lib_path.size() >= PATH_MAX) {
    MS_LOG(INFO) << "Graph tiling lib path is too long: " << default_lib_path;
    return std::nullopt;
  }

  char real_path_mem[PATH_MAX] = {0};
  if (realpath(common::SafeCStr(default_lib_path), real_path_mem) == nullptr) {
    MS_LOG(INFO) << "Graph tiling lib path `" << default_lib_path << "` is invalid.";
    return std::nullopt;
  }
  return std::make_optional<std::string>(real_path_mem);
}

std::optional<std::string> GetCustomLibDirPath() {
  std::string dir_path = common::GetEnv(kEnvMsCustomGraphTilingLibPath);
  if (dir_path.empty()) {
    return std::nullopt;
  }
  char real_path_mem[PATH_MAX] = {0};
  if (realpath(common::SafeCStr(dir_path), real_path_mem) == nullptr || !CheckDirPath(real_path_mem)) {
    MS_LOG(EXCEPTION) << "Current path `" << dir_path << "` is not a valid directory path, please check the env `"
                      << kEnvMsCustomGraphTilingLibPath << "`.";
  }
  return std::make_optional<std::string>(dir_path);
}

std::string GetLibDirPath() {
  auto dir_path = GetCustomLibDirPath();
  if (!dir_path.has_value()) {
    dir_path = GetDefaultLibDirPath();
  }
  if (!dir_path.has_value()) {
    MS_LOG(EXCEPTION) << "Can not get save path for graph tiling lib, please set env `"
                      << kEnvMsCustomGraphTilingLibPath << "`.";
  }
  return dir_path.value();
}
}  // namespace opt
}  // namespace mindspore