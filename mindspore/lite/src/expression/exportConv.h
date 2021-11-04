/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_SRC_EXPRESSION_EXPORTCONV_H_
#define MINDSPORE_LITE_SRC_EXPRESSION_EXPORTCONV_H_

#include "src/expression/export.h"
namespace mindspore {
namespace lite {
class ExportConv : public Export {
 public:
  explicit ExportConv(Export *exp) { this->common_ = exp->common(); }
  void MakeEntry(EXPR *expr) override;

 private:
  std::unique_ptr<mindspore::schema::CNodeT> CreateNode(Node *node, std::vector<uint32_t> inputIndex,
                                                        std::vector<uint32_t> outputIndex) override;
};
}  // namespace lite
}  // namespace mindspore
#endif  // MINDSPORE_LITE_SRC_EXPRESSION_EXPORTCONV_H_