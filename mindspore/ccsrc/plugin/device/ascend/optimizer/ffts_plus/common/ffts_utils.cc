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
#include <dlfcn.h>
#include <sys/stat.h>
#include <string>
#include <vector>
#include <utility>
#include <optional>
#include <memory>
#include "include/common/utils/anfalgo.h"
#include "include/common/utils/utils.h"
#include "plugin/device/ascend/optimizer/ffts_plus/common/slice_info.h"
#include "plugin/device/ascend/optimizer/ffts_plus/common/phony_node.h"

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

void SetFFTSExecOrder(const std::vector<CNodePtr> &node_list) {
  for (const auto &node : node_list) {
    if (common::AnfAlgo::GetCNodeName(node) == kFFTSOpName) {
      std::vector<CNodePtr> exe_order;
      auto ffts_graph = common::AnfAlgo::GetNodeAttr<KernelGraphPtr>(node, kAttrFftsGraph);
      MS_EXCEPTION_IF_NULL(ffts_graph);
      const auto &ffts_node_list = TopoSort(ffts_graph->get_return());
      for (auto ffts_node : ffts_node_list) {
        if (ffts_node->isa<CNode>() && AnfUtils::IsRealKernel(ffts_node)) {
          auto ffts_cnode = ffts_node->cast<CNodePtr>();
          MS_EXCEPTION_IF_NULL(ffts_cnode);
          exe_order.push_back(ffts_cnode);
          if (IsPrimitiveCNode(ffts_cnode, prim::kPrimPhonySplit)) {
            AssignPhonySplitAttr(ffts_cnode);
            continue;
          }
          if (IsPrimitiveCNode(ffts_cnode, prim::kPrimPhonyConcat)) {
            AssignPhonyConcatAttr(ffts_cnode);
          }
        }
      }
      ffts_graph->set_execution_order(exe_order);
    }
  }
}
}  // namespace opt
}  // namespace mindspore
