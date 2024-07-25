/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "pipeline/jit/ps/pass_config.h"
#include <sstream>
#include <memory>
#include "frontend/optimizer/auto_monad_eliminate.h"
#include "frontend/optimizer/cse_pass.h"
#include "frontend/optimizer/irpass/branch_culling.h"
#include "frontend/optimizer/irpass/expand_dump_flag.h"
#include "frontend/optimizer/irpass/meta_fg_eliminate.h"
#include "frontend/optimizer/irpass/parameter_eliminate.h"
#include "frontend/optimizer/irpass/updatestate_eliminate.h"

namespace mindspore {
namespace opt {
bool filter_pass(const std::string &pass_key) { return OptPassConfigLib::Instance().filter_pass(pass_key); }

void update_running_passes(const std::string &pass_key) {
  OptPassConfigLib::Instance().update_running_passes(pass_key);
}
namespace {
OptPassConfig GeneratePassConfig(const py::dict &pass) {
  const auto kRenormalize = py::str("renormalize");
  const auto kOnce = py::str("once");
  const auto kSensitive = py::str("sensitive");
  const auto kOptPassFunc = py::str("pass_func");
  const auto kSubstitutions = py::str("list");
  bool is_once = false;
  bool global_sensitive = false;
  if (pass.contains(kRenormalize) && pass[kRenormalize].cast<bool>()) {
    return OptPassConfig::Renormalize();
  }
  if (pass.contains(kOnce) && pass[kOnce].cast<bool>()) {
    is_once = true;
  }
  if (pass.contains(kSensitive) && pass[kSensitive].cast<bool>()) {
    global_sensitive = true;
  }

  if (pass.contains(kOptPassFunc)) {
    auto pass_func_name = pass[kOptPassFunc].cast<std::string>();
    auto pass_func = OptPassConfigLib::Instance().GetOptimizeFunc(pass_func_name);
    if (pass_func) {
      return OptPassConfig(pass_func);
    }
    MS_LOG(ERROR) << "There is not pass function: " << pass_func_name;
    return OptPassConfig::Renormalize();
  }
  if (pass.contains(kSubstitutions)) {
    auto substitutions = pass[kSubstitutions];
    std::vector<SubstitutionPtr> substitution_list;
    for (auto it = substitutions.begin(); it != substitutions.end(); ++it) {
      auto substitution_name = it->cast<std::string>();
      auto substitution = OptPassConfigLib::Instance().GetSubstitution(substitution_name);
      if (substitution != nullptr) {
        substitution_list.emplace_back(substitution);
      } else {
        MS_LOG(ERROR) << "There is not substitution: " << substitution_name;
      }
    }
    if (substitution_list.empty()) {
      MS_LOG(ERROR) << "The substitution is empty. ";
      return OptPassConfig::Renormalize();
    }
    return OptPassConfig(substitution_list, is_once, global_sensitive);
  }
  MS_LOG(ERROR) << "The OptPassConfig is error. " << pass;
  return OptPassConfig::Renormalize();
}

OptPassGroupMap GeneratePassGroup(const py::list &pass_group_map) {
  OptPassGroupMap pass_map;
  for (auto it = pass_group_map.begin(); it != pass_group_map.end(); ++it) {
    if (!py::isinstance<py::dict>(*it)) {
      MS_LOG(ERROR) << "The pass_group_map is error.  It is not a dict. " << pass_group_map;
      continue;
    }
    auto conf_dict = it->cast<py::dict>();
    const auto kName = py::str("name");
    std::string name = "pass_config";
    if (conf_dict.contains(kName)) {
      name = conf_dict[kName].cast<std::string>();
    }
    auto passCfg = GeneratePassConfig(conf_dict);
    pass_map.emplace_back(name, passCfg);
  }
  return pass_map;
}

std::shared_ptr<Optimizer> GenerateOptimizer(const py::dict &optimizeCfg) {
  const auto kName = py::str("name");
  const auto kOnce = py::str("once");
  const auto kRenormalize = py::str("renormalize");
  const auto kNodeFirst = py::str("node_first");
  const auto kPass_group = py::str("pass_group");
  std::string name;
  pipeline::ResourceBasePtr resource;
  OptPassGroupMap passes;
  bool run_only_once = false;
  bool watch_renormalize = false;
  bool traverse_nodes_first = true;
  if (optimizeCfg.contains(kRenormalize)) {
    watch_renormalize = optimizeCfg[kRenormalize].cast<bool>();
  }
  if (optimizeCfg.contains(kOnce)) {
    run_only_once = optimizeCfg[kOnce].cast<bool>();
  }
  if (optimizeCfg.contains(kNodeFirst)) {
    traverse_nodes_first = optimizeCfg[kNodeFirst].cast<bool>();
  }
  if (optimizeCfg.contains(kName)) {
    name = optimizeCfg[kName].cast<std::string>();
  }
  if (optimizeCfg.contains(kPass_group)) {
    auto py_pass_map = optimizeCfg[kPass_group];
    if (!py::isinstance<py::list>(py_pass_map)) {
      MS_LOG(ERROR) << "The optimizeCfg is error. " << optimizeCfg;
      return nullptr;
    }
    auto pass_group = GeneratePassGroup(py_pass_map);
    return Optimizer::MakeOptimizer(name, resource, pass_group, run_only_once, watch_renormalize, traverse_nodes_first);
  }
  MS_LOG(ERROR) << "There is not pass_group: " << optimizeCfg;
  return nullptr;
}

void GeneratePassItemVector(const py::list &optimize_cfg, std::vector<OptPassConfigLib::PassItem> *passes) {
  for (auto it = optimize_cfg.begin(); it != optimize_cfg.end(); ++it) {
    if (!py::isinstance<py::dict>(*it)) {
      MS_LOG(ERROR) << "The optimize_cfg is error. Item: " << *it;
      continue;
    }
    const auto &optimizerCfg = it->cast<py::dict>();
    const auto kName = py::str("name");
    const auto kFunction = py::str("fun");
    if (optimizerCfg.contains(kFunction)) {
      auto funcName = optimizerCfg[kFunction].cast<std::string>();
      auto passName = optimizerCfg[kName].cast<std::string>();
      auto func = OptPassConfigLib::Instance().GetPassFunc(funcName);
      if (func) {
        passes->emplace_back(OptPassConfigLib::PassItem(passName, func));
      } else {
        MS_LOG(ERROR) << "The optimize_cfg is error. There is not pass function: " << funcName;
      }
      continue;
    }
    auto optimizer = GenerateOptimizer(optimizerCfg);
    if (optimizer) {
      auto f = [optimizer](pipeline::ResourcePtr resource) { return (*optimizer)(resource); };
      passes->emplace_back(OptPassConfigLib::PassItem(optimizer->name(), f));
    } else {
      MS_LOG(ERROR) << "The optimize_cfg is error. Item: " << *it;
    }
  }
}
}  // namespace

void OptPassConfigLib::set_optimize_config(const py::list &optimize_cfg) {
  irpass::OptimizeIRPassLib();
  irpass::ResolveIRPassLib();
  irpass::GradPartialPassLib();
  std::vector<OptPassConfigLib::PassItem> pass_items;
  GeneratePassItemVector(optimize_cfg, &pass_items);
  SetPasses(pass_items);
}

std::string OptPassConfigLib::get_optimize_config() {
  std::stringstream out;
  out << std::endl << "Opt graph functions:" << std::endl;
  std::string split = "\t";
  int i = 0;
  for (const auto &[name, func] : opt_func_map_) {
    out << name << (++i % 3 != 0 ? split : "\r\n");
  }
  out << std::endl << std::endl << "Pass functions:" << std::endl;
  i = 0;
  for (const auto &[name, func] : pass_func_map_) {
    out << name << (++i % 3 != 0 ? split : "\r\n");
  }
  out << std::endl << std::endl << "Opt substitutions:" << std::endl;
  i = 0;
  for (const auto &[name, func] : substitution_map_) {
    out << name << (++i % 3 != 0 ? split : "\r\n");
  }
  out << std::endl << std::endl << "Opt PassItems:" << std::endl;
  i = 0;
  for (const auto &item : passes_) {
    out << item.first << split << (++i % 3 != 0 ? split : "\r\n");
  }
  out << std::endl;
  return out.str();
}
py::list OptPassConfigLib::get_running_passes() {
  py::list ret;
  for (const auto &item : running_passes_) {
    ret.append(py::str(item.c_str()));
  }
  return ret;
}

void OptPassConfigLib::set_config_passes(const py::list &cfg_passes) {
  cfg_passes_.clear();
  running_passes_.clear();
  if (!cfg_passes.empty()) {
    for (auto l : cfg_passes) {
      if (!l.is_none()) {
        cfg_passes_.insert(py::str(l));
      }
    }
  }
}

namespace irpass {
REGISTER_OPT_PASS_CLASS(ParameterEliminator)
REGISTER_OPT_PASS_CLASS(AutoMonadEliminator)
REGISTER_OPT_PASS_CLASS(CSEPass)
REGISTER_OPT_PASS_CLASS(ConvertSwitchReplacement)
REGISTER_OPT_PASS_CLASS(ExpandDumpFlag)
REGISTER_OPT_PASS_CLASS(ExpandMetaFg)
REGISTER_OPT_PASS_CLASS(UpdatestateDependEliminater)
REGISTER_OPT_PASS_CLASS(UpdatestateAssignEliminater)
REGISTER_OPT_PASS_CLASS(UpdatestateLoadsEliminater)
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
