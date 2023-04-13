/**
 * This is the C++ adaptation and derivative work of Myia (https://github.com/mila-iqia/myia/).
 *
 * Copyright 2020-2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPERATOR_COMPOSITE_MULTITYPE_FUNCGRAPH_H_
#define MINDSPORE_CCSRC_FRONTEND_OPERATOR_COMPOSITE_MULTITYPE_FUNCGRAPH_H_

#include <vector>
#include <string>
#include <tuple>
#include <utility>
#include <map>
#include <set>
#include <memory>
#include <algorithm>
#include "pipeline/jit/static_analysis/static_analysis.h"
#include "utils/misc.h"
#include "ir/dtype.h"
#include "ir/meta_func_graph.h"

namespace mindspore {
namespace prim {
class MultitypeFuncGraph : public MetaFuncGraph {
 public:
  explicit MultitypeFuncGraph(const std::string &name, const std::string &doc_url);
  ~MultitypeFuncGraph() override = default;
  MS_DECLARE_PARENT(MultitypeFuncGraph, MetaFuncGraph)

  using specialize_fn = FuncGraph *(*)(TypePtrList);
  // Register a method which specialize based on types vectors.
  virtual void Register(const TypePtrList &types, specialize_fn s_fn);
  virtual void Register(const TypePtrList &types, const py::function &py_fn);
  virtual void PyRegister(const py::tuple &tuple, const py::function &py_fn);

  FuncGraphPtr GenerateFromTypes(const TypePtrList &types) override;
  FuncGraphPtr GeneratePyExecuteFGFromTypes(const TypePtrList &types);
  size_t GetPyFnCacheSize() const { return fn_cache_py_.size(); }
  const TypeListMap<py::function> &GetPyFunctions() const { return fn_cache_py_; }

 private:
  AnfNodePtr GenerateSlicePyExecuteNode(const FuncGraphPtr &fg, const AnfNodePtr &param);
  const std::tuple<py::function, bool, size_t> SignMatch(const TypePtrList &types);
  const std::string PrintMatchFailLog(const TypeListMap<py::function>, const TypePtrList &types, size_t match_max_idx);
  TypeListMap<specialize_fn> fn_cache_;
  TypeListMap<py::function> fn_cache_py_;
  std::string doc_url_;
};

struct OperationStr {
  std::string script_str;
  std::vector<std::string> variable_names;
};

static std::map<std::string, OperationStr> NameToOperation = {
  {"add", OperationStr{"__a__ + __b__", std::vector<std::string>{"__a__", "__b__"}}},
  {"sub", OperationStr{"__a__ - __b__", std::vector<std::string>{"__a__", "__b__"}}},
  {"mul", OperationStr{"__a__ * __b__", std::vector<std::string>{"__a__", "__b__"}}},
  {"div", OperationStr{"__a__ / __b__", std::vector<std::string>{"__a__", "__b__"}}},
  {"mod", OperationStr{"__a__ % __b__", std::vector<std::string>{"__a__", "__b__"}}},
  {"pow", OperationStr{"__a__ ** __b__", std::vector<std::string>{"__a__", "__b__"}}},
  {"uadd", OperationStr{"+__a__", std::vector<std::string>{"__a__"}}},
  {"negative", OperationStr{"-__a__", std::vector<std::string>{"__a__"}}},
  {"floor_div", OperationStr{"__a__ // __b__", std::vector<std::string>{"__a__", "__b__"}}},
  {"equal", OperationStr{"__a__ == __b__", std::vector<std::string>{"__a__", "__b__"}}},
  {"not_equal", OperationStr{"__a__ != __b__", std::vector<std::string>{"__a__", "__b__"}}},
  {"greater", OperationStr{"__a__ > __b__", std::vector<std::string>{"__a__", "__b__"}}},
  {"greater_equal", OperationStr{"__a__ >= __b__", std::vector<std::string>{"__a__", "__b__"}}},
  {"less", OperationStr{"__a__ < __b__", std::vector<std::string>{"__a__", "__b__"}}},
  {"less_equal", OperationStr{"__a__ <= __b__", std::vector<std::string>{"__a__", "__b__"}}},
  {"logical_not", OperationStr{"not __a__", std::vector<std::string>{"__a__"}}},
  {"logical_and", OperationStr{"__a__ and __b__", std::vector<std::string>{"__a__", "__b__"}}},
  {"logical_or", OperationStr{"__a__ or __b__", std::vector<std::string>{"__a__", "__b__"}}},
  {"getitem", OperationStr{"__a__[__b__]", std::vector<std::string>{"__a__", "__b__"}}},
  {"setitem", OperationStr{"__import__('mindspore').common._utils.general_setitem(__a__, __b__, __c__)",
                           std::vector<std::string>{"__a__", "__b__", "__c__"}}},
  {"bitwise_and", OperationStr{"__a__ & __b__", std::vector<std::string>{"__a__", "__b__"}}},
  {"bitwise_or", OperationStr{"__a__ | __b__", std::vector<std::string>{"__a__", "__b__"}}},
  {"bitwise_xor", OperationStr{"__a__ ^ __b__", std::vector<std::string>{"__a__", "__b__"}}},
  {"in", OperationStr{"__a__ in __b__", std::vector<std::string>{"__a__", "__b__"}}},
  {"not_in", OperationStr{"__a__ not in __b__", std::vector<std::string>{"__a__", "__b__"}}},
  {"left_shift", OperationStr{"__a__ << __b__", std::vector<std::string>{"__a__", "__b__"}}},
  {"right_shift", OperationStr{"__a__ >> __b__", std::vector<std::string>{"__a__", "__b__"}}},
};
using MultitypeFuncGraphPtr = std::shared_ptr<MultitypeFuncGraph>;
}  // namespace prim
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_FRONTEND_OPERATOR_COMPOSITE_H_
