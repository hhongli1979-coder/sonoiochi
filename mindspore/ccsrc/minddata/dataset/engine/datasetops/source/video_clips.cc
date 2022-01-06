/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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
#include "minddata/dataset/engine/datasetops/source/video_clips.h"

#include <algorithm>
#include <limits>
#include <utility>

#include "opencv2/imgproc/types_c.h"
#include "opencv2/opencv.hpp"

#ifdef __cplusplus
extern "C" {
#endif
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libswscale/swscale.h>
#include <libswresample/swresample.h>
#include <libavutil/imgutils.h>
#include <libavutil/samplefmt.h>
#include <libavutil/timestamp.h>
#include <libavutil/opt.h>
#ifdef __cplusplus
};
#endif

#include "minddata/dataset/core/cv_tensor.h"
#include "minddata/dataset/include/dataset/datasets.h"

namespace mindspore {
namespace dataset {
constexpr int32_t VideoClips::kClipsLengrthInFrame = 16;
constexpr int32_t VideoClips::kFramesBetweenClips = 1;
constexpr int32_t VideoClips::kFrameRate = 0;
constexpr int32_t VideoClips::kNumWorkers = 0;
constexpr int32_t VideoClips::kVideoWidth = 0;
constexpr int32_t VideoClips::kVideoHeight = 0;
constexpr int32_t VideoClips::kVideoMinDimension = 0;
constexpr int32_t VideoClips::kAudioSamples = 0;
constexpr int32_t VideoClips::kAudioChannels = 0;

VideoClips::VideoClips(const std::vector<std::string> &video_paths,
                       int32_t clip_length_in_frames = kClipsLengrthInFrame,
                       int32_t frames_between_clips = kFramesBetweenClips, int32_t frame_rate = kFrameRate,
                       const std::map<std::string, std::any> &precomputed_metadata = {},
                       int32_t num_workers = kNumWorkers, int32_t video_width = kVideoWidth,
                       int32_t video_height = kVideoHeight, int32_t video_min_dimension = kVideoMinDimension,
                       int32_t video_max_dimension = kVideoMaxDimension, int32_t audio_samples = kAudioSamples,
                       int32_t audio_channels = kAudioChannels)
    : video_paths_(video_paths),
      clip_length_in_frames_(clip_length_in_frames),
      frames_between_clips_(frames_between_clips),
      frame_rate_(std::move(frame_rate)),
      precomputed_metadata_(precomputed_metadata),
      num_workers_(num_workers),
      video_width_(video_width),
      video_height_(video_height),
      video_min_dimension_(video_min_dimension),
      video_max_dimension_(video_max_dimension),
      audio_samples_(audio_samples),
      audio_channels_(audio_channels) {
  if (precomputed_metadata.empty()) {
    ComputeFramePts();
  } else {
    InitFromMetadata(precomputed_metadata);
  }
  ComputeClips(clip_length_in_frames, frames_between_clips, std::move(frame_rate));
}

Status AVFrameToVideo(const AVFrame &frame, std::shared_ptr<Tensor> *output, int32_t dst_width, int32_t dst_height) {
  RETURN_UNEXPECTED_IF_NULL(output);
  av_log_set_level(AV_LOG_ERROR);
  if (dst_width == 0) {
    dst_width = frame.width;
  }
  if (dst_height == 0) {
    dst_height = frame.height;
  }
  cv::Mat mat(cv::Size(dst_width, dst_height), CV_8UC3);
  int cvLinesizes[1];
  cvLinesizes[0] = mat.step1();
  SwsContext *conversion = sws_getContext(frame.width, frame.height, (AVPixelFormat)frame.format, dst_width, dst_height,
                                          AVPixelFormat::AV_PIX_FMT_RGB24, SWS_BILINEAR, nullptr, nullptr, nullptr);
  sws_scale(conversion, frame.data, frame.linesize, 0, frame.height, &mat.data, cvLinesizes);
  sws_freeContext(conversion);
  CVTensorPtr frame_tensor;
  int32_t channels = 3;
  RETURN_IF_NOT_OK(CVTensor::CreateFromMat(mat, channels, &frame_tensor));
  *output = std::static_pointer_cast<Tensor>(frame_tensor);
  return Status::OK();
}

Status AVFrameToAudio(const AVFrame &frame, std::shared_ptr<Tensor> *output, int32_t *dst_rate,
                      int32_t *dst_nb_channels) {
  RETURN_UNEXPECTED_IF_NULL(output);
  RETURN_UNEXPECTED_IF_NULL(dst_rate);
  RETURN_UNEXPECTED_IF_NULL(dst_nb_channels);
  CHECK_FAIL_RETURN_UNEXPECTED(*dst_rate >= 0, "VideoClips: audio_samples must be equal or greater than 0.");
  CHECK_FAIL_RETURN_UNEXPECTED(*dst_nb_channels >= 0, "VideoClips: audio_channels must be equal or greater than 0.");
  int32_t src_rate = frame.sample_rate;
  int64_t src_ch_layout = frame.channel_layout;
  int32_t src_nb_samples = frame.nb_samples;
  int32_t src_channels = frame.channels;
  AVSampleFormat src_sample_fmt = (AVSampleFormat)frame.format;
  *dst_rate = (*dst_rate) == 0 ? src_rate : (*dst_rate);
  *dst_nb_channels = (*dst_nb_channels) == 0 ? src_channels : (*dst_nb_channels);
  AVSampleFormat dst_sample_fmt = (AVSampleFormat)AV_SAMPLE_FMT_FLT;
  struct SwrContext *swr_ctx = swr_alloc();  // Used for resample audio
  int64_t dst_ch_layout = av_get_default_channel_layout(*dst_nb_channels);

  /* set options */
  av_opt_set_int(swr_ctx, "in_channel_layout", src_ch_layout, 0);
  av_opt_set_int(swr_ctx, "in_sample_rate", src_rate, 0);
  av_opt_set_sample_fmt(swr_ctx, "in_sample_fmt", src_sample_fmt, 0);
  av_opt_set_int(swr_ctx, "out_channel_layout", dst_ch_layout, 0);
  av_opt_set_int(swr_ctx, "out_sample_rate", *dst_rate, 0);
  av_opt_set_sample_fmt(swr_ctx, "out_sample_fmt", dst_sample_fmt, 0);

  /* initialize the resampling context */
  if (swr_init(swr_ctx) < 0) {
    RETURN_STATUS_UNEXPECTED("VideoClips: failed to initialize the resampling context.");
  }
  uint8_t **dst_data = nullptr;
  int64_t dst_nb_samples = av_rescale_rnd(src_nb_samples, *dst_rate, src_rate, AV_ROUND_UP);
  int32_t dst_line_size = 0;
  int32_t ret = 0;
  ret =
    av_samples_alloc_array_and_samples(&dst_data, &dst_line_size, *dst_nb_channels, dst_nb_samples, dst_sample_fmt, 0);
  if (ret < 0) {
    RETURN_STATUS_UNEXPECTED("VideoClips: failed to allocate array and sample buffer.");
  }
  /* convert to destination format */
  ret = swr_convert(swr_ctx, dst_data, dst_nb_samples, (const uint8_t **)(&(frame.extended_data[0])), src_nb_samples);
  if (ret < 0) {
    RETURN_STATUS_UNEXPECTED("VideoClips: failed to convert audio.");
  }
  int dst_buf_size = av_samples_get_buffer_size(&dst_line_size, *dst_nb_channels, ret, dst_sample_fmt, 1);
  int32_t audio_length = dst_buf_size / (static_cast<int32_t>(sizeof(float)) * (*dst_nb_channels));
  TensorShape shape({*dst_nb_channels, audio_length});
  RETURN_IF_NOT_OK(Tensor::CreateEmpty(shape, DataType(DataType::DE_FLOAT32), output));
  std::vector<float> audio_vec;
  for (int ch = 0; ch < *dst_nb_channels; ch++) {
    for (int i = ch * sizeof(float); i < dst_buf_size; i += (*dst_nb_channels) * sizeof(float)) {
      float au = 0.0;
      memcpy_s(&au, sizeof(float), dst_data[0] + i, sizeof(float));
      audio_vec.push_back(au);
    }
    std::shared_ptr<Tensor> single_audio;
    RETURN_IF_NOT_OK(Tensor::CreateFromVector(audio_vec, &single_audio));
    RETURN_IF_NOT_OK((*output)->InsertTensor({ch}, single_audio));
    audio_vec.clear();
  }
  if (dst_data) {
    av_freep(&dst_data[0]);
  }
  av_freep(&dst_data);
  swr_free(&swr_ctx);
  return Status::OK();
}

Status DecodePacket(AVCodecContext *dec, const AVPacket *pkt, bool has_pts,
                    std::map<int32_t, std::shared_ptr<Tensor>> *output, const std::vector<int32_t> &pts_range,
                    int32_t dst_width, int32_t dst_height, const std::vector<int32_t> &audio_pts_range,
                    int32_t *dst_rate, int32_t *dst_nb_channels, int *buffer_count, int max_buffer_size) {
  RETURN_UNEXPECTED_IF_NULL(dec);
  RETURN_UNEXPECTED_IF_NULL(pkt);
  RETURN_UNEXPECTED_IF_NULL(output);
  RETURN_UNEXPECTED_IF_NULL(dst_rate);
  RETURN_UNEXPECTED_IF_NULL(dst_nb_channels);
  RETURN_UNEXPECTED_IF_NULL(buffer_count);
  int ret = 0;
  ret = avcodec_send_packet(dec, pkt);
  if (ret < 0) {
    RETURN_STATUS_UNEXPECTED("VideoClips: failed to submit a packet for decoding.");
  }
  AVFrame *frame = nullptr;
  frame = av_frame_alloc();
  while (ret >= 0) {
    std::shared_ptr<Tensor> frame_tensor;
    ret = avcodec_receive_frame(dec, frame);
    if (ret == AVERROR_EOF || ret == AVERROR(EAGAIN)) break;
    int32_t frame_pts = static_cast<int32_t>(av_frame_get_best_effort_timestamp(frame));
    if (!has_pts && dec->codec->type == AVMEDIA_TYPE_VIDEO) {
      frame_pts = static_cast<int32_t>(frame->coded_picture_number) + 1;
    }
    if (dec->codec->type == AVMEDIA_TYPE_VIDEO) {
      if (pts_range.at(0) <= frame_pts && frame_pts <= pts_range.at(1)) {
        RETURN_IF_NOT_OK(AVFrameToVideo(*frame, &frame_tensor, dst_width, dst_height));
        output->insert(std::pair<int32_t, std::shared_ptr<Tensor>>(std::move(frame_pts), frame_tensor));
      }
    }
    if (dec->codec->type == AVMEDIA_TYPE_AUDIO) {
      if (frame_pts >= 0 && (*buffer_count) <= max_buffer_size) {
        RETURN_IF_NOT_OK(AVFrameToAudio(*frame, &frame_tensor, dst_rate, dst_nb_channels));
        output->insert(std::pair<int32_t, std::shared_ptr<Tensor>>(std::move(frame_pts), frame_tensor));
        if (frame_pts >= audio_pts_range[1]) {
          ++(*buffer_count);
        }
      }
    }
    av_frame_unref(frame);
  }
  av_frame_free(&frame);
  return Status::OK();
}

Status OpenCodecContext(int *stream_idx, AVCodecContext **dec_ctx, AVFormatContext *fmt_ctx, AVMediaType type) {
  RETURN_UNEXPECTED_IF_NULL(dec_ctx);
  RETURN_UNEXPECTED_IF_NULL(fmt_ctx);
  RETURN_UNEXPECTED_IF_NULL(stream_idx);
  int stream_index = -1;
  AVStream *st = nullptr;
  AVCodec *dec = nullptr;

  stream_index = av_find_best_stream(fmt_ctx, type, -1, -1, nullptr, 0);
  if (stream_index < 0 && type == AVMEDIA_TYPE_AUDIO) {
    *stream_idx = stream_index;
    return Status::OK();
  } else if (stream_index < 0) {
    RETURN_STATUS_UNEXPECTED("VideoClips: could not find stream in input file.");
  } else {
    st = fmt_ctx->streams[stream_index];
    dec = avcodec_find_decoder(st->codecpar->codec_id);
    if (!dec) {
      RETURN_STATUS_UNEXPECTED("VideoClips: failed to find codec.");
    }
    *dec_ctx = avcodec_alloc_context3(dec);
    if (!*dec_ctx) {
      RETURN_STATUS_UNEXPECTED("VideoClips: failed to allocate the codec context.");
    }
    if (avcodec_parameters_to_context(*dec_ctx, st->codecpar) < 0) {
      RETURN_STATUS_UNEXPECTED("VideoClips: failed to copy codec parameters to decoder context.");
    }
    (*dec_ctx)->pkt_timebase = fmt_ctx->streams[stream_index]->time_base;
    if (avcodec_open2(*dec_ctx, dec, nullptr) < 0) {
      RETURN_STATUS_UNEXPECTED("VideoClips: failed to open codec.");
    }
  }
  *stream_idx = stream_index;
  return Status::OK();
}

Status ReadVideoTimestamps(const std::string &filename, std::shared_ptr<Tensor> *video_pts, float *video_fps,
                           bool *has_pts) {
  RETURN_UNEXPECTED_IF_NULL(video_pts);
  RETURN_UNEXPECTED_IF_NULL(video_fps);
  RETURN_UNEXPECTED_IF_NULL(has_pts);
  AVFormatContext *fmt_ctx = nullptr;
  av_register_all();
  if ((avformat_open_input(&fmt_ctx, filename.c_str(), nullptr, nullptr)) < 0) {
    avformat_close_input(&fmt_ctx);
    RETURN_IF_NOT_OK(Tensor::CreateEmpty(TensorShape({0}), DataType(DataType::DE_INT64), video_pts));
    *has_pts = false;
    *video_fps = 0;
    return Status::OK();
  }
  if (avformat_find_stream_info(fmt_ctx, nullptr) < 0) {
    avformat_close_input(&fmt_ctx);
    RETURN_IF_NOT_OK(Tensor::CreateEmpty(TensorShape({0}), DataType(DataType::DE_INT64), video_pts));
    *has_pts = false;
    *video_fps = 0;
    return Status::OK();
  }
  int32_t video_stream_idx = -1;
  AVCodecContext *video_dec_ctx;
  RETURN_IF_NOT_OK(OpenCodecContext(&video_stream_idx, &video_dec_ctx, fmt_ctx, AVMEDIA_TYPE_VIDEO));
  AVStream *stream = fmt_ctx->streams[video_stream_idx];
  *video_fps = static_cast<float>(stream->avg_frame_rate.num) / stream->avg_frame_rate.den;
  AVFrame *frame = nullptr;
  AVPacket *pkt = nullptr;
  pkt = av_packet_alloc();
  frame = av_frame_alloc();
  std::vector<int64_t> pts_vec;
  std::vector<int64_t> coded_number_vec;
  int32_t ret = 0;
  while (av_read_frame(fmt_ctx, pkt) >= 0) {
    if (pkt->stream_index == video_stream_idx) {
      ret = avcodec_send_packet(video_dec_ctx, pkt);
      if (ret < 0) {
        RETURN_STATUS_UNEXPECTED("VideoClips: failed to receive packet.");
      }
      while (ret >= 0) {
        ret = avcodec_receive_frame(video_dec_ctx, frame);
        if (ret < 0) {
          if (ret == AVERROR_EOF || ret == AVERROR(EAGAIN)) {
            break;
          } else {
            RETURN_STATUS_UNEXPECTED("VideoClips: failed to receive frame.");
          }
        }
        pts_vec.push_back(static_cast<int64_t>(av_frame_get_best_effort_timestamp(frame)));
        int64_t coded_picture_number = static_cast<int64_t>(frame->coded_picture_number);
        coded_number_vec.push_back(coded_picture_number + 1);
        if (av_frame_get_best_effort_timestamp(frame) < 0) {
          *has_pts = false;
        }
        av_frame_unref(frame);
      }
    }
    av_packet_unref(pkt);
  }

  // flush
  ret = avcodec_send_packet(video_dec_ctx, nullptr);
  while (ret >= 0) {
    ret = avcodec_receive_frame(video_dec_ctx, frame);
    if (ret < 0) {
      if (ret == AVERROR_EOF || ret == AVERROR(EAGAIN)) {
        break;
      } else {
        RETURN_STATUS_UNEXPECTED("VideoClips: failed to receive frame.");
      }
    }
    if (video_dec_ctx->codec->type == AVMEDIA_TYPE_VIDEO) {
      pts_vec.push_back(static_cast<int64_t>(av_frame_get_best_effort_timestamp(frame)));
      int64_t coded_picture_number = static_cast<int64_t>(frame->coded_picture_number);
      coded_number_vec.push_back(coded_picture_number + 1);
      if (av_frame_get_best_effort_timestamp(frame) < 0) {
        *has_pts = false;
      }
    }
    av_frame_unref(frame);
  }
  avcodec_free_context(&video_dec_ctx);
  avformat_close_input(&fmt_ctx);
  av_packet_free(&pkt);
  av_frame_free(&frame);
  if (*has_pts) {
    std::sort(pts_vec.begin(), pts_vec.end());
    RETURN_IF_NOT_OK(Tensor::CreateFromVector(pts_vec, video_pts));
  } else {
    std::sort(coded_number_vec.begin(), coded_number_vec.end());
    RETURN_IF_NOT_OK(Tensor::CreateFromVector(coded_number_vec, video_pts));
  }
  return Status::OK();
}

Status TransImageSize(int32_t src_width, int32_t src_height, int32_t video_width, int32_t video_height,
                      int32_t video_min_dimension, int32_t video_max_dimension, int32_t *dst_width,
                      int32_t *dst_height) {
  RETURN_UNEXPECTED_IF_NULL(dst_width);
  RETURN_UNEXPECTED_IF_NULL(dst_height);
  CHECK_FAIL_RETURN_UNEXPECTED(src_width > 0, "VideoClips: the width of video frames must be greater than 0.");
  CHECK_FAIL_RETURN_UNEXPECTED(src_height > 0, "VideoClips: the height of video frames must be greater than 0.");
  if (video_width == 0 && video_height == 0 && video_min_dimension == 0 && video_max_dimension == 0) {
    *dst_width = src_width;
    *dst_height = src_height;
  } else if (video_width == 0 && video_height == 0) {
    if (video_min_dimension != 0 && video_max_dimension != 0) {
      if (src_width < src_height) {
        *dst_width = video_min_dimension;
        *dst_height = video_max_dimension;
      } else {
        *dst_height = video_min_dimension;
        *dst_width = video_max_dimension;
      }
    } else if (video_min_dimension != 0) {
      if (src_width < src_height) {
        *dst_width = video_min_dimension;
        *dst_height = static_cast<int32_t>(static_cast<double>(src_height) / src_width * video_min_dimension);
      } else {
        *dst_height = video_min_dimension;
        *dst_width = static_cast<int32_t>(static_cast<double>(src_width) / src_height * video_min_dimension);
      }
    } else {
      if (src_width < src_height) {
        *dst_height = video_max_dimension;
        *dst_width = static_cast<int32_t>(static_cast<double>(src_width) / src_height * video_max_dimension);
      } else {
        *dst_width = video_max_dimension;
        *dst_height = static_cast<int32_t>(static_cast<double>(src_height) / src_width * video_max_dimension);
      }
    }
  } else if (video_min_dimension == 0 && video_max_dimension == 0) {
    if (video_width != 0 && video_height != 0) {
      *dst_width = video_width;
      *dst_height = video_height;
    } else if (video_width != 0) {
      *dst_width = video_width;
      *dst_height = static_cast<int32_t>(static_cast<double>(src_height) / src_width * video_width);
    } else {
      *dst_height = video_height;
      *dst_width = static_cast<int32_t>(static_cast<double>(src_width) / src_height * video_height);
    }
  } else {
    RETURN_STATUS_UNEXPECTED("VideoClips: invalid video size.");
  }
  return Status::OK();
}

Status FlushVideoFrame(AVCodecContext *dec_ctx, std::map<int32_t, std::shared_ptr<Tensor>> *frames,
                       const std::vector<int> &pts_range, int dst_width, int dst_height) {
  RETURN_UNEXPECTED_IF_NULL(dec_ctx);
  RETURN_UNEXPECTED_IF_NULL(frames);
  int res = avcodec_send_packet(dec_ctx, nullptr);
  AVFrame *frame = nullptr;
  frame = av_frame_alloc();
  while (res >= 0 && avcodec_receive_frame(dec_ctx, frame) >= 0) {
    int32_t frame_pts = static_cast<int32_t>(av_frame_get_best_effort_timestamp(frame));
    if (frame_pts < 0) {
      frame_pts = static_cast<int32_t>(frame->coded_picture_number) + 1;
    }
    std::shared_ptr<Tensor> output;
    if (pts_range.at(0) <= frame_pts && frame_pts <= pts_range.at(1)) {
      RETURN_IF_NOT_OK(AVFrameToVideo(*frame, &output, dst_width, dst_height));
    }
    if (output) {
      frames->insert(std::pair<int32_t, std::shared_ptr<Tensor>>(std::move(frame_pts), output));
    }
    av_frame_unref(frame);
  }
  av_frame_free(&frame);
  return Status::OK();
}

Status ReadFrames(AVFormatContext *fmt_ctx, AVCodecContext *dec_ctx, int32_t stream_idx, bool has_pts,
                  const std::vector<int32_t> &pts_range, int32_t dst_width, int32_t dst_height, int32_t *dst_rate,
                  int32_t *dst_nb_channels, std::map<int32_t, std::shared_ptr<Tensor>> *frames) {
  RETURN_UNEXPECTED_IF_NULL(fmt_ctx);
  RETURN_UNEXPECTED_IF_NULL(dec_ctx);
  RETURN_UNEXPECTED_IF_NULL(dst_rate);
  RETURN_UNEXPECTED_IF_NULL(dst_nb_channels);
  RETURN_UNEXPECTED_IF_NULL(frames);
  AVPacket *pkt = nullptr;
  pkt = av_packet_alloc();
  int buffer_count = 0, max_buffer_size = 5;
  av_seek_frame(fmt_ctx, stream_idx, pts_range[0], AVSEEK_FLAG_BACKWARD);
  while (av_read_frame(fmt_ctx, pkt) >= 0) {
    std::map<int32_t, std::shared_ptr<Tensor>> frame_tensor;
    if (pkt->stream_index == stream_idx && buffer_count <= max_buffer_size) {
      RETURN_IF_NOT_OK(DecodePacket(dec_ctx, pkt, has_pts, &frame_tensor, pts_range, dst_width, dst_height, pts_range,
                                    dst_rate, dst_nb_channels, &buffer_count, max_buffer_size));
      frames->insert(frame_tensor.begin(), frame_tensor.end());
    }
    av_packet_unref(pkt);
  }
  av_packet_free(&pkt);
  if (dec_ctx->codec->type == AVMEDIA_TYPE_VIDEO) {
    RETURN_IF_NOT_OK(FlushVideoFrame(dec_ctx, frames, pts_range, dst_width, dst_height));
  }
  // delete surplus audio frames
  if (dec_ctx->codec->type == AVMEDIA_TYPE_AUDIO) {
    if (frames->size() > 0 && pts_range[0] > 0 && frames->find(pts_range[0]) == frames->end()) {
      auto it = frames->begin();
      int32_t pre_audio_pts = it->first;
      std::shared_ptr<Tensor> pre_audio = it->second;
      while (it->first < pts_range[0] && it != frames->end()) {
        pre_audio_pts = it->first;
        pre_audio = it->second;
        frames->erase(it++);
      }
      frames->insert(std::pair<int32_t, std::shared_ptr<Tensor>>(pre_audio_pts, pre_audio));
    } else {
      auto it = frames->begin();
      while (it->first < pts_range[0] && it != frames->end()) {
        frames->erase(it++);
      }
    }
  }
  for (auto it = frames->begin(); it != frames->end();) {
    if (it->first > pts_range[1]) {
      frames->erase(it++);
    } else {
      ++it;
    }
  }
  return Status::OK();
}

Status AlignAudioFrames(const std::map<int32_t, std::shared_ptr<Tensor>> &audio_frames,
                        const std::vector<int32_t> &pts_range, int32_t audio_channels, std::shared_ptr<Tensor> *audio) {
  RETURN_UNEXPECTED_IF_NULL(audio);
  std::vector<int32_t> aframe_pts;
  auto it = audio_frames.begin();
  int num_samples = it->second->shape()[1] * audio_frames.size();
  std::shared_ptr<Tensor> aframes;
  RETURN_IF_NOT_OK(Tensor::CreateEmpty(
    TensorShape({static_cast<int32_t>(audio_frames.size()), audio_channels, it->second->shape()[1]}),
    DataType(DataType::DE_FLOAT32), &aframes));
  int frame_idx = 0;
  for (it = audio_frames.begin(); it != audio_frames.end(); ++it) {
    aframe_pts.emplace_back(it->first);
    aframes->InsertTensor({frame_idx}, it->second);
    ++frame_idx;
  }
  aframes->Reshape(TensorShape({audio_channels, num_samples}));
  int64_t start = aframe_pts[0];
  int64_t end = aframe_pts[aframe_pts.size() - 1];
  float step_per_aframe = static_cast<float>(end - start + 1) / static_cast<float>(num_samples);
  int s_idx = 0;
  int e_idx = num_samples;
  if (start < pts_range[0]) {
    s_idx = static_cast<int>((pts_range[0] - start) / step_per_aframe);
  }
  if (end > pts_range[1]) {
    e_idx = e_idx + static_cast<int>((pts_range[1] - end) / step_per_aframe);
  }
  if (s_idx > e_idx) {
    TensorShape audio_shape({audio_channels, 0});
    RETURN_IF_NOT_OK(Tensor::CreateEmpty(audio_shape, DataType(DataType::DE_FLOAT32), audio));
  } else {
    TensorShape audio_shape({audio_channels, e_idx - s_idx});
    std::vector<dsize_t> slice_idxs;
    for (int i = s_idx; i < e_idx; i++) {
      slice_idxs.emplace_back(i);
    }
    RETURN_IF_NOT_OK(aframes->Slice(audio, std::vector<SliceOption>({SliceOption(true), SliceOption(slice_idxs)})));
  }
  return Status::OK();
}

Status ReadVideoFromFile(const std::string &filename, int32_t video_width, int32_t video_height,
                         int32_t video_min_dimension, int32_t video_max_dimension,
                         const std::vector<int32_t> &pts_range, int32_t audio_samples, int32_t audio_channels,
                         bool has_pts, std::shared_ptr<Tensor> *video, std::shared_ptr<Tensor> *audio,
                         std::map<std::string, int32_t> *info) {
  RETURN_UNEXPECTED_IF_NULL(video);
  RETURN_UNEXPECTED_IF_NULL(audio);
  RETURN_UNEXPECTED_IF_NULL(info);
  AVFormatContext *fmt_ctx = nullptr;
  AVCodecContext *video_dec_ctx;
  AVCodecContext *audio_dec_ctx;
  av_register_all();
  if (avformat_open_input(&fmt_ctx, filename.c_str(), nullptr, nullptr) < 0) {
    RETURN_STATUS_UNEXPECTED("VideoClips: failed to open file: " + filename);
  }
  if (avformat_find_stream_info(fmt_ctx, nullptr) < 0) {
    RETURN_STATUS_UNEXPECTED("VideoClips: failed to find stream: " + filename);
  }
  int32_t video_stream_idx = -1;
  int32_t audio_stream_idx = -1;
  RETURN_IF_NOT_OK(OpenCodecContext(&video_stream_idx, &video_dec_ctx, fmt_ctx, AVMEDIA_TYPE_VIDEO));
  RETURN_IF_NOT_OK(OpenCodecContext(&audio_stream_idx, &audio_dec_ctx, fmt_ctx, AVMEDIA_TYPE_AUDIO));
  if (audio_stream_idx > -1) {
    info->insert(std::pair<std::string, int32_t>("audio_fps", audio_samples));
  }
  AVStream *stream = fmt_ctx->streams[video_stream_idx];
  float video_fps = static_cast<float>(av_q2d(stream->time_base));
  std::vector<int32_t> audio_pts_range = {0, 0};
  if (audio_stream_idx > -1) {
    float start_pts_sec = static_cast<float>(pts_range[0] * av_q2d(stream->time_base));
    float end_pts_sec = static_cast<float>(pts_range[1] * av_q2d(stream->time_base));
    int32_t audio_start_pts =
      static_cast<int32_t>(std::floor(start_pts_sec * (1 / av_q2d(fmt_ctx->streams[audio_stream_idx]->time_base))));
    int32_t audio_end_pts =
      static_cast<int32_t>(std::ceil(end_pts_sec * (1 / av_q2d(fmt_ctx->streams[audio_stream_idx]->time_base))));
    audio_pts_range.clear();
    audio_pts_range.emplace_back(audio_start_pts);
    audio_pts_range.emplace_back(audio_end_pts);
  }
  info->insert(std::pair<std::string, float>("video_fps", video_fps));
  int32_t src_width = static_cast<int32_t>(stream->codecpar->width);
  int32_t src_height = static_cast<int32_t>(stream->codecpar->height);
  int32_t dst_width = 0;
  int32_t dst_height = 0;
  RETURN_IF_NOT_OK(TransImageSize(src_width, src_height, video_width, video_height, video_min_dimension,
                                  video_max_dimension, &dst_width, &dst_height));
  std::map<int32_t, std::shared_ptr<Tensor>> video_frames;
  std::map<int32_t, std::shared_ptr<Tensor>> audio_frames;
  if (video_stream_idx > -1) {
    RETURN_IF_NOT_OK(ReadFrames(fmt_ctx, video_dec_ctx, video_stream_idx, has_pts, pts_range, dst_width, dst_height,
                                &audio_samples, &audio_channels, &video_frames));
  }
  if (audio_stream_idx > -1) {
    RETURN_IF_NOT_OK(ReadFrames(fmt_ctx, audio_dec_ctx, audio_stream_idx, has_pts, audio_pts_range, dst_width,
                                dst_height, &audio_samples, &audio_channels, &audio_frames));
  }
  avcodec_free_context(&video_dec_ctx);
  if (audio_stream_idx > -1) {
    avcodec_free_context(&audio_dec_ctx);
  }
  avformat_close_input(&fmt_ctx);
  TensorShape video_shape({static_cast<int32_t>(video_frames.size()), dst_height, dst_width, 3});
  RETURN_IF_NOT_OK(Tensor::CreateEmpty(video_shape, DataType(DataType::DE_UINT8), video));
  int video_idx = 0;
  for (auto &video_frame : video_frames) {
    RETURN_IF_NOT_OK((*video)->InsertTensor({video_idx}, video_frame.second));
    video_idx++;
  }
  if (audio_frames.size() > 0) {
    RETURN_IF_NOT_OK(AlignAudioFrames(audio_frames, audio_pts_range, audio_channels, audio));
  } else {
    TensorShape audio_shape({1, 0});
    RETURN_IF_NOT_OK(Tensor::CreateEmpty(audio_shape, DataType(DataType::DE_FLOAT32), audio));
  }
  return Status::OK();
}

Status VideoClips::ComputeClipsForVideo(const std::shared_ptr<Tensor> &video_pts, int32_t clip_length_in_frames,
                                        int32_t frames_between_clips, float fps, float frame_rate,
                                        std::shared_ptr<Tensor> *clips, std::shared_ptr<Tensor> *idxs) {
  RETURN_UNEXPECTED_IF_NULL(clips);
  RETURN_UNEXPECTED_IF_NULL(idxs);
  CHECK_FAIL_RETURN_UNEXPECTED(clip_length_in_frames > 0, "VideoClips: clip_length_in_frames must be greater than 0.");
  CHECK_FAIL_RETURN_UNEXPECTED(frames_between_clips > 0, "VideoClips: frames_between_clips must be greater than 0.");
  // If for some reason the video doesn't have fps set the fps to 1. The value doesn't matter, because video_pts is
  // empty anyway.
  if (fps == 0) {
    fps = 1;
  }
  if (frame_rate == 0) {
    frame_rate = fps;
  }
  double total_frames = static_cast<double>(video_pts->Size()) * (frame_rate / fps);
  std::vector<int64_t> resample_idxs;
  RETURN_IF_NOT_OK(ResampleVideoIdx(static_cast<int>(total_frames), fps, frame_rate, &resample_idxs));
  std::vector<int64_t>::iterator idxs_iter = resample_idxs.begin();
  std::vector<int64_t> resample_video_pts;
  int64_t pts = 0;
  for (; idxs_iter != resample_idxs.end(); ++idxs_iter) {
    RETURN_IF_NOT_OK(video_pts->GetItemAt<int64_t>(&pts, {*idxs_iter}));
    resample_video_pts.push_back(pts);
  }

  int32_t clip_num = 0;
  for (int i = 0; i < resample_video_pts.size(); i += frames_between_clips) {
    if (resample_video_pts.size() - i < clip_length_in_frames) {
      break;
    }
    clip_num++;
  }
  if (clip_num == 0) {
    RETURN_IF_NOT_OK(Tensor::CreateEmpty(TensorShape({1}), DataType(DataType::DE_INT64), clips));
    RETURN_IF_NOT_OK(Tensor::CreateEmpty(TensorShape({1}), DataType(DataType::DE_INT64), idxs));
    return Status::OK();
  }
  RETURN_IF_NOT_OK(
    Tensor::CreateEmpty(TensorShape({clip_num, clip_length_in_frames}), DataType(DataType::DE_INT64), clips));
  RETURN_IF_NOT_OK(
    Tensor::CreateEmpty(TensorShape({clip_num, clip_length_in_frames}), DataType(DataType::DE_INT64), idxs));
  int32_t clip_idx = 0;
  int32_t frame_idx = 0;
  for (int i = 0; i < resample_video_pts.size(); i++) {
    RETURN_IF_NOT_OK((*clips)->SetItemAt<int64_t>({clip_idx, frame_idx}, resample_video_pts.at(i)));
    RETURN_IF_NOT_OK((*idxs)->SetItemAt<int64_t>({clip_idx, frame_idx}, resample_idxs.at(i)));
    frame_idx++;
    if (frame_idx % clip_length_in_frames == 0) {
      clip_idx++;
      frame_idx = 0;
      i = i + frames_between_clips - clip_length_in_frames;
      if (clip_idx >= clip_num) {
        break;
      }
    }
  }
  return Status::OK();
}

void VideoClips::ComputeClips(int32_t num_frames, int32_t step, float frame_rate = 0) {
  frame_rate_ = frame_rate;
  std::shared_ptr<Tensor> video_clips;
  std::shared_ptr<Tensor> video_idxs;
  for (int32_t i = 0; i < video_fps_.size(); i++) {
    Status ret =
      ComputeClipsForVideo(video_pts_.at(i), num_frames, step, video_fps_.at(i), frame_rate, &video_clips, &video_idxs);
    if (ret.IsOk()) {
      if (video_clips->shape().Size() == 1) {
        MS_LOG(WARNING) << "UserWarning: There aren't enough frames in the current video to get a clip for the given "
                           "clip length and frames between clips. The video (and potentially others) will be skipped.";
      }
      clips.emplace_back(video_clips);
      resampling_idxs.emplace_back(video_idxs);
    } else {
      MS_LOG(WARNING) << "VideoClips: invalid file, failed to compute clips: " << video_paths_.at(i);
    }
  }
  int64_t cumsum = 0;
  for (int32_t i = 0; i < clips.size(); i++) {
    if (clips.at(i)->shape().Size() == 1) {
      cumulative_sizes_.emplace_back(cumsum);
    } else {
      cumsum += clips.at(i)->shape()[0];
      cumulative_sizes_.emplace_back(cumsum);
    }
  }
}

Status VideoClips::NumVideos(int64_t *num) {
  RETURN_UNEXPECTED_IF_NULL(num);
  *num = video_paths_.size();
  return Status::OK();
}

Status VideoClips::NumClips(int64_t *num) {
  RETURN_UNEXPECTED_IF_NULL(num);
  if (cumulative_sizes_.empty()) {
    *num = 0;
  } else {
    *num = cumulative_sizes_.at(cumulative_sizes_.size() - 1);
  }
  return Status::OK();
}

Status VideoClips::GetClipLocation(int64_t idx, int64_t *video_idx, int64_t *clip_idx) {
  RETURN_UNEXPECTED_IF_NULL(video_idx);
  RETURN_UNEXPECTED_IF_NULL(clip_idx);
  for (*video_idx = 0; *video_idx < cumulative_sizes_.size(); (*video_idx)++) {
    if (idx < cumulative_sizes_.at(*video_idx)) {
      break;
    }
  }
  if (*video_idx == 0) {
    *clip_idx = idx;
  } else {
    *clip_idx = idx - cumulative_sizes_.at(*video_idx - 1);
  }
  return Status::OK();
}

Status VideoClips::ResampleVideoIdx(int64_t num_frames, float original_fps, float new_fps, std::vector<int64_t> *idxs) {
  RETURN_UNEXPECTED_IF_NULL(idxs);
  new_fps = new_fps == 0 ? original_fps : new_fps;
  CHECK_FAIL_RETURN_UNEXPECTED(new_fps > 0, "VideoClips: the new frame rate must be greater than 0.");
  double step = static_cast<double>(original_fps) / new_fps;
  for (int32_t i = 0; i < num_frames; i++) {
    double idx = std::floor(i * step);
    idxs->push_back(static_cast<int64_t>(idx));
  }
  return Status::OK();
}

void VideoClips::ComputeFramePts() {
  for (int32_t i = 0; i < video_paths_.size(); i++) {
    std::shared_ptr<Tensor> pts;
    float video_fps = 0;
    bool has_pts = true;
    Status res = ReadVideoTimestamps(video_paths_.at(i), &pts, &video_fps, &has_pts);
    if (res.IsOk()) {
      video_pts_.emplace_back(pts);
      video_fps_.emplace_back(video_fps);
      has_pts_.emplace_back(has_pts);
    } else {
      res = Tensor::CreateEmpty(TensorShape({0}), DataType(DataType::DE_INT64), &pts);
      video_pts_.emplace_back(pts);
      video_fps_.emplace_back(0);
      has_pts_.emplace_back(false);
    }
  }
}

void VideoClips::InitFromMetadata(const std::map<std::string, std::any> &metadata) {
  if (!metadata.empty()) {
    std::vector<std::string> video_paths;
    std::vector<float> video_fps;
    std::vector<std::shared_ptr<Tensor>> video_pts;
    std::vector<bool> has_pts;
    for (auto md : metadata) {
      if (md.first.c_str()) {
        if (strcmp(md.first.c_str(), "video_paths") == 0) {
          video_paths = std::any_cast<std::vector<std::string>>(md.second);
        } else if (strcmp(md.first.c_str(), "video_fps") == 0) {
          video_fps = std::any_cast<std::vector<float>>(md.second);
        } else if (strcmp(md.first.c_str(), "video_pts") == 0) {
          video_pts = std::any_cast<std::vector<std::shared_ptr<Tensor>>>(md.second);
        } else if (strcmp(md.first.c_str(), "has_pts") == 0) {
          has_pts = std::any_cast<std::vector<bool>>(md.second);
        }
      }
    }
    video_paths_ = video_paths;
    video_pts_ = video_pts;
    video_fps_ = video_fps;
    has_pts_ = has_pts;
  }
}

Status VideoClips::GetClip(int64_t idx, std::shared_ptr<Tensor> *video, std::shared_ptr<Tensor> *audio,
                           std::map<std::string, int32_t> *info, int64_t *video_idx) {
  RETURN_UNEXPECTED_IF_NULL(video);
  RETURN_UNEXPECTED_IF_NULL(audio);
  RETURN_UNEXPECTED_IF_NULL(info);
  RETURN_UNEXPECTED_IF_NULL(video_idx);
  int64_t clips_num = 0;
  RETURN_IF_NOT_OK(NumClips(&clips_num));
  if (idx >= clips_num || idx < 0) {
    RETURN_STATUS_UNEXPECTED("VideoClips: Index " + std::to_string(idx) + " out of range (" +
                             std::to_string(clips_num) + " number of clips).");
  }
  int64_t clip_idx = 0;
  RETURN_IF_NOT_OK(GetClipLocation(idx, video_idx, &clip_idx));
  std::string video_path = video_paths_.at(*video_idx);
  bool has_pts = has_pts_.at(*video_idx);
  std::shared_ptr<Tensor> video_clips = clips.at(*video_idx);
  int64_t start_pts = -1;
  int64_t end_pts = -1;
  RETURN_IF_NOT_OK(video_clips->GetItemAt<int64_t>(&start_pts, {clip_idx, 0}));
  RETURN_IF_NOT_OK(video_clips->GetItemAt<int64_t>(&end_pts, {clip_idx, clip_length_in_frames_ - 1}));
  std::vector<int32_t> pts_range({static_cast<int32_t>(start_pts), static_cast<int32_t>(end_pts)});
  RETURN_IF_NOT_OK(ReadVideoFromFile(video_path, video_width_, video_height_, video_min_dimension_,
                                     video_max_dimension_, pts_range, audio_samples_, audio_channels_, has_pts, video,
                                     audio, info));
  if (frame_rate_ != 0) {
    std::shared_ptr<Tensor> resample_frame;
    std::shared_ptr<Tensor> resampling_idx;
    std::vector<SliceOption> resample_options = {SliceOption(std::vector<dsize_t>({clip_idx}))};
    RETURN_IF_NOT_OK((resampling_idxs.at(*video_idx))->Slice(&resampling_idx, resample_options));
    auto iter = resampling_idx->begin<int64_t>();
    int64_t resample_base = *iter;
    std::vector<dsize_t> slice_vec;
    for (; iter != resampling_idx->end<int64_t>(); iter++) {
      slice_vec.push_back((*iter) - resample_base);
    }

    std::vector<SliceOption> slice_options = {SliceOption(slice_vec)};
    RETURN_IF_NOT_OK((*video)->Slice(&resample_frame, slice_options));
    *video = resample_frame;
    info->insert(std::pair<std::string, float>("video_fps", frame_rate_));
  }
  // CHECK_FAIL_RETURN_UNEXPECTED((*video)->shape()[0] == clip_length_in_frames_,
  //                              "VideoClips: the number of frames and the clip length in frames are not equal.");
  return Status::OK();
}

Status VideoClips::SubSet(const std::vector<int64_t> &indices, std::shared_ptr<VideoClips> *video_clips) {
  RETURN_UNEXPECTED_IF_NULL(video_clips);
  std::vector<std::string> video_paths;
  std::vector<std::shared_ptr<Tensor>> video_pts;
  std::vector<float> video_fps;
  std::vector<bool> has_pts;
  for (int32_t i = 0; i < indices.size(); i++) {
    video_paths.emplace_back(video_paths_.at(indices[i]));
    video_fps.emplace_back(video_fps_.at(indices[i]));
    video_pts.emplace_back(video_pts_.at(indices[i]));
    has_pts.emplace_back(has_pts_.at(indices[i]));
  }
  std::map<std::string, std::any> precomputed_metadata;
  precomputed_metadata.insert(std::pair<std::string, std::any>("video_paths", std::move(video_paths)));
  precomputed_metadata.insert(std::pair<std::string, std::any>("video_fps", std::move(video_fps)));
  precomputed_metadata.insert(std::pair<std::string, std::any>("video_pts", std::move(video_pts)));
  precomputed_metadata.insert(std::pair<std::string, std::any>("has_pts", std::move(has_pts)));
  *video_clips = std::make_shared<VideoClips>(
    video_paths, clip_length_in_frames_, frames_between_clips_, frame_rate_, precomputed_metadata, num_workers_,
    video_width_, video_height_, video_min_dimension_, video_max_dimension_, audio_samples_, audio_channels_);
  return Status::OK();
}
}  // namespace dataset
}  // namespace mindspore