/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_BACKEND_OPTITIMIZER_TRT_PASS_OP_FACTORY_H_
#define MINDSPORE_CCSRC_BACKEND_OPTITIMIZER_TRT_PASS_OP_FACTORY_H_

#include <functional>
#include <unordered_map>
#include <NvInfer.h>
#include "base/base.h"
#include "ir/anf.h"
#include "include/api/status.h"
#include "backend/optimizer/trt_pass/trt_converter.h"
#include "backend/optimizer/trt_pass/layer_input.h"

namespace mindspore::opt {
using ConvertResult = std::pair<bool, std::vector<LayerInput>>;
using ConvertFunc = std::function<ConvertResult(FuncGraphPtr, AnfNodePtr, TrtConverterPtr)>;
class GpuConverterFactory {
 public:
  ~GpuConverterFactory() = default;

  static GpuConverterFactory &GetInstance() {
    static GpuConverterFactory instance;
    return instance;
  }

  void Register(const std::string &op_name, ConvertFunc func) {
    if (op_convert_map_.count(op_name)) {
      MS_LOG(EXCEPTION) << "Operator: " << op_name << " re-registered.";
    }
    op_convert_map_.insert(std::make_pair(op_name, func));
  }

  ConvertFunc GetConvertFunc(const std::string &op_name) {
    auto iter = op_convert_map_.find(op_name);
    if (iter == op_convert_map_.end()) {
      MS_LOG(EXCEPTION) << "Operator: " << op_name << " not support.";
    }
    return iter->second;
  }

 private:
  std::unordered_map<std::string, ConvertFunc> op_convert_map_;
};

class GpuConverterRegister {
 public:
  GpuConverterRegister(const std::string &op_name, ConvertFunc func) {
    GpuConverterFactory::GetInstance().Register(op_name, func);
  }
};

#define MS_TRT_CONVERTER_FUNC_REG(OPNAME) \
  static const GpuConverterRegister(Gpu##OPNAME##ConverterRegister)(#OPNAME, Gpu##OPNAME##TrtConverter);

#define MS_TRT_COVERTER_DECLARE(OPNAME) \
  ConvertResult Gpu##OPNAME##TrtConverter(FuncGraphPtr func_graph, AnfNodePtr node, TrtConverterPtr context)

}  // namespace mindspore::opt
#endif  // MINDSPORE_CCSRC_BACKEND_OPTITIMIZER_TRT_PASS_OP_FACTORY_H_