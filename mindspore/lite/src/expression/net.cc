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

#include "src/expression/net.h"
#include "src/expression/export.h"

namespace mindspore {
namespace lite {

void Net::RenameOps(std::string name) {
  for (auto itr : ops_) itr->set_name(name + "/" + itr->name());
}

mindspore::schema::MetaGraphT *Net::MakeMs() {
  Export exp;
  return exp.MakeMs(output_);
}

std::vector<EXPR *> Net::construct(const std::vector<EXPR *> &inputs) {
  if (!output_.empty()) {
    if (input_.size() != inputs.size()) {
      MS_LOG(ERROR) << "input size mismatch, should be " << input_.size() << " got " << inputs.size();
      return {};
    }
    EXPR::Replace(output_, input_, inputs);
  } else {
    MS_LOG(ERROR) << "no network construction function";
  }
  return output_;
}

Net::~Net() {
  for (auto &itr:ops_) delete itr;
  ops_.clear();
  // EXPR::Delete(output_);
  output_.clear();
}

}  // namespace lite
}  // namespace mindspore
