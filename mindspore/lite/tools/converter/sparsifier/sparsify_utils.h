/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_SPARSIFIER_SPARSIFY_UTILS_H
#define MINDSPORE_LITE_TOOLS_CONVERTER_SPARSIFIER_SPARSIFY_UTILS_H

#include <dirent.h>
#include <sys/stat.h>
#include <memory>
#include <string>
#include <cmath>
#include <array>
#include <vector>
#include <algorithm>
#include <limits>
#include <utility>
#include "tools/converter/graphdef_transform.h"
#include "schema/inner/model_generated.h"
#include "ops/mat_mul.h"
#include "ops/lstm.h"
#include "ops/fusion/full_connection.h"
#include "include/errorcode.h"
#include "ir/func_graph.h"
#include "ir/anf.h"
#include "include/model.h"
#include "base/base.h"
#include "ir/primitive.h"
#include "abstract/dshape.h"
#include "src/lite_session.h"
#include "src/common/file_utils.h"
#include "tools/converter/sparsifier/sparsifier.h"

namespace mindspore::lite::sparsify {
  constexpr size_t kMaxNum1024 = 1024;
  constexpr double kWeightLearningRate = 1e-5;
  constexpr double kBiasLearningRate = 1e-4;
  constexpr double kEpsilon = 1e-9;
  constexpr size_t kMillisecondsBase = 10;


  struct PostSparsifyConfig {
    std::vector<std::string> image_paths;
    uint32_t batch_count{50};
    uint32_t epoch_num{50};
    uint32_t thread_num{1};
    std::vector<std::vector<std::vector<int>>> input_shapes;  // different input
  };

  struct SessionModel {
    session::LiteSession *session{nullptr};
    Model *model{nullptr};
  };

/**
 * 1. when op's weight size > mWeightSize just skip
 * 2. only do conv/deconv/convdepthwise/deconvdepthwise/mul/matmul/batchmatmul quantization
 * 3. when conv/deconv/convdepthwise/deconvdepthwise ops' weight channel size > covWeightQuantChannelThreshold just skip
 * */
  class SparsifyStrategy {
  public:
    explicit SparsifyStrategy(size_t weightSize);

    ~SparsifyStrategy() = default;

    bool CanConvOpSparsified(const CNodePtr &node) const;

    bool CanMulOpSparsified(const CNodePtr &node) const;

    static bool CanOpPostSparsified(const AnfNodePtr &node);

    bool CanTensorSparsified(const AnfNodePtr &inputNode) const;

    size_t m_weight_size_;

  private:
    static const std::vector<std::string> conv_types_;
  };

  constexpr float delta = 0.1;
  constexpr float ratio = 10.0;
  constexpr int percent = 10;
  constexpr int quant_param_size = 32 * 8;



  STATUS
  UpdateTensorDataAndSize(const tensor::TensorPtr &weight, void *quant_datas, int new_size, TypeId new_data_type);

  int CalChannels(const ShapeVector &dims, int channel_cnt, bool *channel_at_first);

  void CalQuantAssitInfo(const PrimitivePtr &primitive, const ShapeVector &shapes, int index, bool *channel_at_first,
                         int *channel_cnt);


  std::string NodePrimitiveType(const CNodePtr &cnode);

  STATUS ParseConfigFile(std::string config_file, PostSparsifyConfig *post_sparsify_config);

  SessionModel CreateSessionByFuncGraph(const FuncGraphPtr &func_graph, const converter::Flags &flags, int thread_num);

  STATUS CollectCalibInputs(const std::vector<std::string> &input_dirs, size_t count_limited,
                            std::vector<std::vector<std::string>> *inputs);

  STATUS CopyInputDataToTensor(size_t input_index, size_t image_index,
                               const std::vector<std::vector<std::string>> &images,
                               mindspore::tensor::MSTensor *tensor);

  FuncGraphPtr CopyFuncGraph(const FuncGraphPtr &);

  void GetLiteParameter(const AnfNodePtr &node, ParameterPtr *param_node, tensor::TensorPtr *tensor_info);
}  // namespace mindspore::lite::sparsify
#endif //MINDSPORE_LITE_TOOLS_CONVERTER_SPARSIFIER_SPARSIFY_UTILS_H
