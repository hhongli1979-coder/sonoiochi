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

#include "mindspore/lite/tools/converter/optimizer/graph/model_input_format_preprocess_pass.h"
#include "utils/log_adapter.h"
#include "mindspore/lite/tools/converter/common/converter_op_utils.h"
#include "mindspore/lite/tools/converter/common/node_util.h"
#include "mindspore/lite/tools/common/errorcode.h"

namespace mindspore {
namespace lite {
STATUS ModelInputFormatPreProcessPass::Run(GraphDefT *graph) {
  MS_ASSERT(graph != nullptr);
  for (auto &subGraph : graph->subgraphs) {
    MS_ASSERT(subGraph != nullptr);
    for (auto inputIndex : subGraph->inputIndex) {
      if (subGraph->allTensors[inputIndex]->dims.size() == 4) {
        std::vector<int32_t> tmpDims(subGraph->allTensors[inputIndex]->dims);
        auto status =
          NodeUtils::ConvertDims(Format_NCHW, tmpDims, Format_NHWC, &subGraph->allTensors[inputIndex]->dims);
        if (status == RET_OK) {
          subGraph->allTensors[inputIndex]->format = Format_NHWC;
        } else {
          MS_LOGE("ConvertDims from NHWC to NCHW error: %d", status);
          return RET_ERROR;
        }
      } else {
        subGraph->allTensors[inputIndex]->format = Format_NHWC;
      }
    }
  }
  return RET_OK;
}
}  // namespace lite
}  // namespace mindspore
