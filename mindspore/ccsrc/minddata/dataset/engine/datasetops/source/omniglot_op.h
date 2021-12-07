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
#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_OMNIGLOT_OP_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_OMNIGLOT_OP_H_

#include <algorithm>
#include <deque>
#include <map>
#include <memory>
#include <queue>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "minddata/dataset/core/tensor.h"
#include "minddata/dataset/engine/data_schema.h"
#include "minddata/dataset/engine/datasetops/parallel_op.h"
#include "minddata/dataset/engine/datasetops/source/image_folder_op.h"
#include "minddata/dataset/engine/datasetops/source/sampler/sampler.h"
#ifndef ENABLE_ANDROID
#include "minddata/dataset/kernels/image/image_utils.h"
#else
#include "minddata/dataset/kernels/image/lite_image_utils.h"
#endif
#include "minddata/dataset/util/path.h"
#include "minddata/dataset/util/queue.h"
#include "minddata/dataset/util/services.h"
#include "minddata/dataset/util/status.h"
#include "minddata/dataset/util/wait_post.h"

namespace mindspore {
namespace dataset {
// Forward declares.
template <typename T>
class Queue;

using ImageLabelPair = std::shared_ptr<std::pair<std::string, int32_t>>;
using FolderImagesPair = std::shared_ptr<std::pair<std::string, std::queue<ImageLabelPair>>>;

class OmniglotOp : public ImageFolderOp {
 public:
  // Constructor
  // @param int32_t num_wkrs - Num of workers reading images in parallel.
  // @param std::string file_dir - dir directory of ImageNetFolder.
  // @param int32_t queue_size - connector queue size.
  // @param bool background - Use the background dataset or the evaluation dataset.
  // @param bool do_decode - Decode the images after reading.
  // @param std::unique_ptr<DataSchema> data_schema - schema of Omniglot dataset.
  // @param std::unique_ptr<SamplerRT> sampler - sampler tells OmniglotOp what to read.
  OmniglotOp(int32_t num_wkrs, std::string file_dir, int32_t queue_size, bool background, bool do_decode,
             std::unique_ptr<DataSchema> data_schema, std::shared_ptr<SamplerRT> sampler);

  // Destructor.
  ~OmniglotOp() = default;

  /// A print method typically used for debugging.
  /// @param out
  /// @param show_all
  void Print(std::ostream &out, bool show_all) const override;

  /// This function is a hack! It is to return the num_class and num_rows. The result
  /// returned by this function may not be consistent with what image_folder_op is going to return
  /// user this at your own risk!
  static Status CountRowsAndClasses(const std::string &path, int64_t *num_rows, int64_t *num_classes);

  /// Op name getter
  /// @return Name of the current Op.
  std::string Name() const override { return "OmniglotOp"; }

  /// \brief Base-class override for GetNumClasses.
  /// \param[out] num_classes the number of classes.
  /// \return Status of the function.
  Status GetNumClasses(int64_t *num_classes) override;

 private:
  /// @param std::string & dir - dir to walk all images
  /// @param int64_t * cnt - number of non folder files under the current dir
  /// @return
  Status RecursiveWalkFolder(Path *dir) override;
};
}  // namespace dataset
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_OMNIGLOT_OP_H_
