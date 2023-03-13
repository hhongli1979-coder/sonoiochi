/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_LITE_INCLUDE_INFERRUNNER_H_
#define MINDSPORE_LITE_INCLUDE_INFERRUNNER_H_

#include <map>
#include <string>
#include <vector>
#include <memory>
#include "include/api/format.h"
#include "include/api/status.h"
#include "include/api/types.h"
#include "include/registry/converter_context.h"
#include "include/api/dual_abi_helper.h"

namespace mindspore {
/// \brief InferRunner provides C++ API for user to perform inference.
///
/// \note TODO
///
/// \note TODO
class MS_API InferRunner {
 public:
  InferRunner();
  inline InferRunner(converter::FmkType fmk_type, const std::string &model_file, const std::string &output_file = "",
                     const std::string &weight_file = "");
  ~InferRunner() = default;

  Status Convert();
  void *Convert(size_t *data_size);
  inline Status Convert(converter::FmkType fmk_type, const std::string &model_file, const std::string &output_file = "",
                        const std::string &weight_file = "");

  std::vector<MSTensor> GetInputs();
  std::vector<MSTensor> GetOutputs();
  Status Predict(const std::vector<MSTensor> &inputs, std::vector<MSTensor> *outputs,
                 const MSKernelCallBack &before = nullptr, const MSKernelCallBack &after = nullptr);

 private:
  InferRunner(converter::FmkType fmk_type, const std::vector<char> &model_file, const std::vector<char> &output_file,
              const std::vector<char> &weight_file);
  Status Convert(converter::FmkType fmk_type, const std::vector<char> &model_file, const std::vector<char> &output_file,
                 const std::vector<char> &weight_file);
  std::shared_ptr<ConverterPara> data_;  // TODO need to include model.h
  std::shared_ptr<ModelImpl> impl_;

};

InferRunner::InferRunner(converter::FmkType fmk_type, const std::string &model_file, const std::string &output_file,
                         const std::string &weight_file)
    : InferRunner(fmk_type, StringToChar(model_file), StringToChar(output_file), StringToChar(weight_file)) {}

}

Status InferRunner::Convert(converter::FmkType fmk_type, const std::string &model_file, const std::string &output_file,
                            const std::string &weight_file) {
  return Convert(fmk_type, StringToChar(model_file), StringToChar(output_file), StringToChar(weight_file));
}
}  // namespace mindspore
#endif  // MINDSPORE_LITE_INCLUDE_INFERRUNNER_H_
