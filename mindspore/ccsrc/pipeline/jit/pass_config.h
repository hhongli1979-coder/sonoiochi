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

#ifndef MINDSPORE_CCSRC_PIPELINE_JIT_PASS_CONFIG_H_
#define MINDSPORE_CCSRC_PIPELINE_JIT_PASS_CONFIG_H_

#include <vector>
#include <functional>
#include <utility>
#include <string>
#include "pybind11/pybind11.h"
#include "pipeline/jit/resource.h"
#include "frontend/optimizer/optimizer.h"
#include "pipeline/jit/pass.h"

namespace mindspore {
namespace opt {
class OptPassConfigLib {
 public:
  void Clear() {
    opt_func_map_.clear();
    substitution_map_.clear();
    passes_.clear();
  }
  ~OptPassConfigLib() = default;
  void set_compile_config(const py::list &optimize_cfg);
  using PassFunc = std::function<bool(pipeline::ResourcePtr)>;
  using PassItem = std::pair<std::string, PassFunc>;
  void RegistOptimizeFunc(const std::string &name, const OptimizeGraphFunc &func) { opt_func_map_[name] = func; }
  OptimizeGraphFunc GetOptimizeFunc(const std::string &name) {
    auto it = opt_func_map_.find(name);
    if (it != opt_func_map_.end()) {
      return it->second;
    }
    return OptimizeGraphFunc();
  }
  void RegistPassFunc(const std::string &name, const PassFunc &func) { pass_func_map_[name] = func; }
  PassFunc GetPassFunc(const std::string &name) {
    auto it = pass_func_map_.find(name);
    if (it != pass_func_map_.end()) {
      return it->second;
    }
    return PassFunc();
  }
  void RegistSubstitution(const SubstitutionPtr &substitution) {
    substitution_map_[substitution->name_] = substitution;
  }
  SubstitutionPtr GetSubstitution(const std::string &name) {
    auto it = substitution_map_.find(name);
    if (it != substitution_map_.end()) {
      return it->second;
    }
    return nullptr;
  }
  void SetPasses(const std::vector<PassItem> &passes) { passes_ = passes; }
  std::vector<PassItem> GetPasses() {
    int i = 0;
    std::string split = "\t";
    for (const auto &item : passes_) {
      MS_LOG(DEBUG) << item.first << split << (++i % 3 != 0 ? split : "\r\n");
    }
    return passes_;
  }

  static OptPassConfigLib &Instance() {
    static OptPassConfigLib instance;
    return instance;
  }
  std::string get_pass_information();

 private:
  OptPassConfigLib() = default;
  static inline mindspore::HashMap<std::string, OptimizeGraphFunc> opt_func_map_;
  static inline mindspore::HashMap<std::string, SubstitutionPtr> substitution_map_;
  static inline mindspore::HashMap<std::string, PassFunc> pass_func_map_;
  static inline std::vector<PassItem> passes_;
};

class RegistOptimizeFunc {
 public:
  RegistOptimizeFunc(const std::string &name, const opt::OptimizeGraphFunc &func) {
    OptPassConfigLib::Instance().RegistOptimizeFunc(name, func);
  }
  RegistOptimizeFunc() = delete;
  ~RegistOptimizeFunc() = default;
};

class RegistPassFunc {
 public:
  RegistPassFunc(const std::string &name, const OptPassConfigLib::PassFunc &func) {
    OptPassConfigLib::Instance().RegistPassFunc(name, func);
  }
  RegistPassFunc() = delete;
  ~RegistPassFunc() = default;
};

}  // namespace opt

#define REGISTER_OPT_PASS_CLASS(name)                                          \
  namespace {                                                                  \
  static auto helper_opt_pass_##name = opt::RegistOptimizeFunc(#name, name()); \
  }

#define REGISTER_OPT_PASS_FUNC(name)                                                                 \
  namespace {                                                                                        \
  static auto helper_opt_pass_##name = opt::RegistOptimizeFunc(#name, opt::OptimizeGraphFunc(name)); \
  }

#define REGISTER_PASS_FUNC_IMPL(name)                                                                      \
  namespace {                                                                                              \
  static auto helper_pass_func_##name = opt::RegistPassFunc(#name, opt::OptPassConfigLib::PassFunc(name)); \
  }

}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PIPELINE_JIT_PASS_CONFIG_H_
