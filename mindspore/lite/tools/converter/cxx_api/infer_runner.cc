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
#include "include/converter.h"
#include "include/api/data_type.h"
#include "tools/converter/cxx_api/converter_para.h"
#include "tools/converter/converter_context.h"
#include "tools/converter/converter.h"
#include "src/common/log_adapter.h"

namespace mindspore {
namespace {
}  // namespace
namespace lite {
int RunConverter(const std::shared_ptr<ConverterPara> &data_);
}
InferRunner::InferRunner() {
  data_ = std::make_shared<ConverterPara>();
  if (data_ == nullptr) {
    MS_LOG(ERROR) << "Create ConverterPara failed";
  }
}

InferRunner::InferRunner(converter::FmkType fmk_type, const std::vector<char> &model_file,
                         const std::vector<char> &output_file, const std::vector<char> &weight_file) {
  data_ = std::make_shared<ConverterPara>();
  if (data_ != nullptr) {
    data_->fmk_type = fmk_type;
    data_->model_file = CharToString(model_file);
    data_->output_file = CharToString(output_file);
    data_->weight_file = CharToString(weight_file);
  } else {
    MS_LOG(ERROR) << "Create ConverterPara failed";
  }
}

Status InferRunner::Convert() {
  if (data_ != nullptr) {
    Status ret = Status(static_cast<StatusCode>(lite::RunConverter(data_, nullptr, nullptr, false)));
    data_->decrypt_key.clear();  // clear key
    data_->encrypt_key.clear();  // clear key
    if (ret != kSuccess) {
      MS_LOG(ERROR) << "Convert model failed, ret=" << ret;
    }
    return ret;
  } else {
    return kLiteError;
  }
}

void *InferRunner::Convert(size_t *data_size) {
  void *model_data = nullptr;
  if (data_ != nullptr) {
    Status ret = Status(static_cast<StatusCode>(lite::RunConverter(data_, &model_data, data_size, true)));
    data_->decrypt_key.clear();  // clear key
    data_->encrypt_key.clear();  // clear key
    if (ret != kSuccess) {
      MS_LOG(ERROR) << "Convert model failed, ret=" << ret;
    }
  } else {
    MS_LOG(ERROR) << "Convert model failed, data is null.";
  }
  return model_data;
}

Status InferRunner::Convert(converter::FmkType fmk_type, const std::vector<char> &model_file,
                            const std::vector<char> &output_file, const std::vector<char> &weight_file) {
  if (data_ != nullptr) {
    data_->fmk_type = fmk_type;
    data_->model_file = CharToString(model_file);
    data_->output_file = CharToString(output_file);
    data_->weight_file = CharToString(weight_file);
    Status ret = InferRunner::Convert();
    if (ret != kSuccess) {
      MS_LOG(ERROR) << "Convert model " << CharToString(model_file) << " failed, ret=" << ret;
    }
    lite::ConverterInnerContext::GetInstance()->Free();
    return ret;
  } else {
    MS_LOG(ERROR) << "Convert model " << CharToString(model_file) << " failed, data is null.";
    return kLiteError;
  }
}
}  // namespace mindspore
