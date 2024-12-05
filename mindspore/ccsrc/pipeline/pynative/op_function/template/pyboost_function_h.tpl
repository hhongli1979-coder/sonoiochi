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

#ifndef MINDSPORE_CCSRC_PIPELINE_PYBOOST_FUNCTION_${macro_name}_H
#define MINDSPORE_CCSRC_PIPELINE_PYBOOST_FUNCTION_${macro_name}_H

#include "include/common/pybind_api/api_register.h"
#include "pipeline/pynative/pynative_execute.h"
#include "pipeline/pynative/grad/grad_utils.h"
#include "pipeline/pynative/pynative_utils.h"
#include "pipeline/pynative/op_function/converter.h"
#include "pybind_api/gil_scoped_long_running.h"
#include "pipeline/pynative/predict_out_type_map.h"
#include "pipeline/pynative/forward/forward_task.h"
#include "op_def/auto_generate/gen_ops_def.h"
#include "pybind_api/hal/comm_handle_py.h"
${include_op_header}

namespace mindspore::pynative {

py::object ME_EXPORT Pyboost_${class_name}(const py::args &args);
py::object ME_EXPORT Pyboost_${class_name}_Base(const PrimitivePtr &prim, const py::list &args);

class ME_EXPORT ${class_name}PrimAdapter: public PrimitiveFunctionAdapter {
  public:
   ${class_name}PrimAdapter();
   ~${class_name}PrimAdapter();
   std::string name() override;
   py::object Call(const py::list &args);
};


}// namespace mindspore::pynative

#endif  // MINDSPORE_CCSRC_PIPELINE_PYBOOST_FUNCTION_${macro_name}_H