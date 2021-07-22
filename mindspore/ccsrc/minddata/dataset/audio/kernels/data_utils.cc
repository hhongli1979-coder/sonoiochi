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
#include <vector>
#include "minddata/dataset/audio/kernels/data_utils.h"
#include "minddata/dataset/kernels/image/image_utils.h"

#include <opencv2/core/eigen.hpp>

namespace mindspore {
namespace dataset {

template <typename T>
inline Status ComputeDeltasHelperCV(const TensorPtr specgram, TensorPtr *out, const DataType &datatype,
                                    const BorderType &border_types, int allfreqs, int n_frame, int n) {
  try {
    using VectorXT = Eigen::Matrix<T, Eigen::Dynamic, 1>;
    using MatrixXT = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
    // using Eigen::Map;
    // auto datatype = specgram->type();
    auto cvtype = datatype.AsCVType();
    auto b_type = GetCVBorderType(border_types);
    int32_t denom = n * (n + 1) * (n * 2 + 1) / 3;
    //   int32_t denom = n * (n + 1) * (2 * n + 1) / 3;
    // twice sum of integer squared
    MatrixXT kernel = VectorXT::LinSpaced(2 * n + 1, -n, n).transpose();
    // 2n+1
    cv::Mat cv_kernel;
    cv::eigen2cv(kernel, cv_kernel);
    cv::Point anchor{n, 0};
    RETURN_IF_NOT_OK(Tensor::CreateEmpty(TensorShape{allfreqs, n_frame}, datatype, out));
    void *out_data = const_cast<uchar *>((*out)->GetBuffer());
    cv::Mat out_map{cv::Size(n_frame, allfreqs), cvtype, out_data};

    void *in_data = const_cast<uchar *>(specgram->GetBuffer());
    cv::Mat in_map{cv::Size(n_frame, allfreqs), cvtype, in_data};  // cv::Size(width,height)
    //
    cv::filter2D(in_map, out_map, /*ddepth*/ -1, cv_kernel, anchor, /*delta*/ 0, b_type);
    out_map = out_map / T(denom);
    return Status::OK();
  } catch (const cv::Exception &e) {
    RETURN_STATUS_UNEXPECTED("ComputeDeltasHelperCV: " + std::string(e.what()));
  }
}

Status ComputeDeltas(const TensorPtr specgram, TensorPtr *out, int32_t win_length, const BorderType &mode) {
  CHECK_FAIL_RETURN_UNEXPECTED(win_length >= 3, "ComputeDeltas: expected win_length>=3\n");
  CHECK_FAIL_RETURN_UNEXPECTED(specgram->type().IsFloat(),
                               "ComputeDeltas: expected specgram datatype is float32 or float 64");
  TensorPtr specgram_local = specgram;
  auto raw_shape = specgram_local->shape();
  int32_t rank = specgram_local->Rank();
  CHECK_FAIL_RETURN_UNEXPECTED(rank == 2 || rank == 3, "ComputeDeltas: expected specgram tensor dim is 2 or 3.\n");
  int32_t allfreqs = raw_shape[0];
  int32_t n_frames = raw_shape[1];
  if (rank == 3) {
    allfreqs = raw_shape[0] * raw_shape[1];
    n_frames = raw_shape[2];
    specgram_local->Reshape(TensorShape{allfreqs, n_frames});
  }
  int32_t n = (win_length - 1) / 2;
  auto datatype = specgram->type();
  switch (datatype.value()) {
    case DataType::DE_FLOAT32:
      RETURN_IF_NOT_OK(ComputeDeltasHelperCV<float>(specgram_local, out, datatype, mode, allfreqs, n_frames, n));
      break;
    case DataType::DE_FLOAT64:
      RETURN_IF_NOT_OK(ComputeDeltasHelperCV<double>(specgram_local, out, datatype, mode, allfreqs, n_frames, n));
      break;
    default:
      RETURN_STATUS_SYNTAX_ERROR("ComputeDeltas: expected specgram datatype is float32 or float 64");
      break;
  }
  RETURN_IF_NOT_OK((*out)->Reshape(raw_shape));
  RETURN_IF_NOT_OK(specgram_local->Reshape(raw_shape));
  return Status::OK();
}

}  // namespace dataset
}  // namespace mindspore
