/**
 * Copyright 2019-2023 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_KERNELS_IMAGE_VIDEO_UTILS_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_KERNELS_IMAGE_VIDEO_UTILS_H_

#include <map>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>
#if defined(_WIN32) || defined(_WIN64)
#undef HAVE_STDDEF_H
#undef HAVE_STDLIB_H
#elif __APPLE__
#include <sys/param.h>
#include <sys/mount.h>
#endif
#include "minddata/dataset/core/tensor.h"
#include "minddata/dataset/kernels/tensor_op.h"
#include "minddata/dataset/util/status.h"
#include "minddata/dataset/util/validators.h"

namespace mindspore {
namespace dataset {
/// \brief Read the video, audio, metadata from a video file. It supports AVI, H264, H265, MOV, MP4, WMV files.
/// \param[in] filename The path to the videoe file to be read.
/// \param[out] video_output The video frames of the video file.
/// \param[out] audio_output The audio frames of the video file.
/// \param[out] metadata_output The metadata contains video_fps, audio_fps.
/// \param[in] start_pts The start presentation timestamp of the video.
/// \param[in] end_pts The end presentation timestamp of the video.
/// \param[in] pts_unit The unit for the timestamps, can be one of ["pts", "sec"].
/// \return The status code.
Status ReadVideo(const std::string &filename, std::shared_ptr<Tensor> *video_output,
                 std::shared_ptr<Tensor> *audio_output, std::map<std::string, std::string> *metadata_output,
                 float start_pts, float end_pts, const std::string &pts_unit);

/// \brief Write the visual and audio into a video file. It supports AVI, H264, H265, MOV, MP4, WMV files.
/// \param[in] filename The path to the file to be written.
/// \param[in] visual_data The visual data to be written.
/// \param[in] visual_fps The visual frames per second.
/// \param[in] visual_codec The name of the visual codec.
/// \param[in] audio_data The audio data to be written.
/// \param[in] audio_fps The audio sample rate, typically 44100 or 48000.
/// \param[in] audio_codec The name of the audio codec.
/// \param[in] video_options The dictionary containing options.
/// \return The status code.
Status WriteVideo(const std::string &filename, const std::shared_ptr<Tensor> &visual_data, float visual_fps,
                  const std::string &visual_codec, const std::shared_ptr<Tensor> &audio_data, int audio_fps,
                  const std::string &audio_codec, const std::map<std::string, std::string> &video_options);
}  // namespace dataset
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_KERNELS_IMAGE_VIDEO_UTILS_H_
