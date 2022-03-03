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
#ifndef _WIN32
#include "minddata/dataset/engine/datasetops/source/video_clips.h"

#include <algorithm>
#include <limits>
#include <utility>

#include "opencv2/opencv.hpp"
#include "opencv2/imgproc/types_c.h"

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

#include "minddata/dataset/api/python/pybind_conversion.h"
#include "minddata/dataset/core/cv_tensor.h"
#include "minddata/dataset/include/dataset/datasets.h"

namespace mindspore {
namespace dataset {
constexpr int32_t VideoClips::kClipsLengrthInFrame = 16;
constexpr int32_t VideoClips::kFramesBetweenClips = 1;
constexpr int32_t VideoClips::kFrameRate = std::numeric_limits<int32_t>::quiet_NaN();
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
      frame_rate_(frame_rate),
      precomputed_metadata_(precomputed_metadata),
      num_workers_(num_workers),
      video_width_(video_width),
      video_height_(video_height),
      video_min_dimension_(video_min_dimension),
      video_max_dimension_(video_max_dimension),
      audio_samples_(audio_samples),
      audio_channels_(audio_channels) {
  if (precomputed_metadata.empty()) {
    Status rc = VideoClips::ComputeFramePts_();
    assert(rc.IsOk());
  } else {
    Status rc = VideoClips::InitFromMetadata_(precomputed_metadata);
    assert(rc.IsOk());
  }
  Status rc = VideoClips::ComputeClips(clip_length_in_frames, frames_between_clips, frame_rate);
  assert(rc.IsOk());
}

Status AVFrameToVideo(const AVFrame &frame, std::shared_ptr<Tensor> *output, int32_t dst_width, int32_t dst_height) {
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
                                          AVPixelFormat::AV_PIX_FMT_BGR24, SWS_BILINEAR, NULL, NULL, NULL);
  sws_scale(conversion, frame.data, frame.linesize, 0, frame.height, &mat.data, cvLinesizes);
  sws_freeContext(conversion);
  CVTensorPtr frame_tensor;
  int32_t channels = 3;
  RETURN_IF_NOT_OK(CVTensor::CreateFromMat(mat, channels, &frame_tensor));
  *output = std::static_pointer_cast<Tensor>(frame_tensor);
  return Status::OK();
}

Status AVFrameToAudio(const AVFrame &frame, std::shared_ptr<Tensor> *output, int32_t dst_rate,
                      int32_t dst_nb_channels) {
  CHECK_FAIL_RETURN_UNEXPECTED(dst_nb_channels > 0,
                               "VideoClips: the destination audio channel must be greater than 0.");
  int32_t src_rate = frame.sample_rate;
  int64_t src_ch_layout = frame.channel_layout;
  int32_t src_nb_samples = frame.nb_samples;
  AVSampleFormat src_sample_fmt = (AVSampleFormat)frame.format;
  AVSampleFormat dst_sample_fmt = (AVSampleFormat)AV_SAMPLE_FMT_DBL;
  struct SwrContext *swr_ctx = swr_alloc();  // Used for resample audio
  int64_t dst_ch_layout = av_get_default_channel_layout(dst_nb_channels);
  /* set options */
  av_opt_set_int(swr_ctx, "in_channel_layout", src_ch_layout, 0);
  av_opt_set_int(swr_ctx, "in_sample_rate", src_rate, 0);
  av_opt_set_sample_fmt(swr_ctx, "in_sample_fmt", src_sample_fmt, 0);

  av_opt_set_int(swr_ctx, "out_channel_layout", dst_ch_layout, 0);
  av_opt_set_int(swr_ctx, "out_sample_rate", dst_rate, 0);
  av_opt_set_sample_fmt(swr_ctx, "out_sample_fmt", dst_sample_fmt, 0);

  /* initialize the resampling context */
  if (swr_init(swr_ctx) < 0) {
    RETURN_STATUS_UNEXPECTED("VideoClips: failed to initialize the resampling context.");
  }
  uint8_t **dst_data = NULL;
  int64_t dst_nb_samples = av_rescale_rnd(src_nb_samples, dst_rate, src_rate, AV_ROUND_UP);
  int32_t dst_linesize = 0;
  int32_t ret = 0;
  ret =
    av_samples_alloc_array_and_samples(&dst_data, &dst_linesize, dst_nb_channels, dst_nb_samples, dst_sample_fmt, 0);
  if (ret < 0) {
    RETURN_STATUS_UNEXPECTED("VideoClips: failed to alloc and sample audio.");
  }
  /* convert to destination format */
  ret = swr_convert(swr_ctx, dst_data, dst_nb_samples, (const uint8_t **)(&(frame.extended_data[0])), src_nb_samples);
  if (ret < 0) {
    RETURN_STATUS_UNEXPECTED("VideoClips: failed to convert video to destination format.");
  }
  int dst_bufsize = av_samples_get_buffer_size(&dst_linesize, dst_nb_channels, ret, dst_sample_fmt, 1);
  std::vector<float> audio_vec;
  for (int i = 0; i < dst_bufsize; i += sizeof(float)) {
    float au = 0.0;
    memcpy(&au, dst_data[0] + i, sizeof(float));
    audio_vec.push_back(static_cast<float>(dst_data[0][i]));
  }
  if (dst_data) av_freep(&dst_data[0]);
  av_freep(&dst_data);
  swr_free(&swr_ctx);
  TensorShape shape({dst_nb_channels, static_cast<int32_t>(audio_vec.size() / dst_nb_channels)});
  RETURN_IF_NOT_OK(Tensor::CreateFromVector(audio_vec, shape, output));
  return Status::OK();
}

Status DecodePacket(AVCodecContext *dec, const AVPacket *pkt, std::shared_ptr<Tensor> *output,
                    const std::vector<int64_t> &pts_range, int32_t dst_width, int32_t dst_height, int32_t dst_rate,
                    int32_t dst_nb_channels) {
  AVFrame *frame = NULL;
  int ret = 0;
  ret = avcodec_send_packet(dec, pkt);
  if (ret < 0) {
    RETURN_STATUS_UNEXPECTED("VideoClips: failed to submit a packet for decoding.");
  }
  frame = av_frame_alloc();
  while (ret >= 0) {
    ret = avcodec_receive_frame(dec, frame);
    if (ret < 0) {
      if (ret == AVERROR_EOF || ret == AVERROR(EAGAIN)) break;
    }
    int64_t frame_pts = static_cast<int64_t>(frame->pts);
    if (dec->codec->type == AVMEDIA_TYPE_VIDEO) {
      if (pts_range.at(0) <= frame_pts && frame_pts <= pts_range.at(1)) {
        RETURN_IF_NOT_OK(AVFrameToVideo(*frame, output, dst_width, dst_height));
      }
    }
    if (dec->codec->type == AVMEDIA_TYPE_AUDIO) {
      if (pts_range.at(0) <= frame_pts && frame_pts <= pts_range.at(1)) {
        RETURN_IF_NOT_OK(AVFrameToAudio(*frame, output, dst_rate, dst_nb_channels));
      }
    }
    av_frame_unref(frame);
  }
  av_frame_free(&frame);
  return Status::OK();
}

Status OpenCodecContext(int *stream_idx, AVCodecContext **dec_ctx, AVFormatContext *fmt_ctx, AVMediaType type) {
  int stream_index = -1;
  AVStream *st = NULL;
  AVCodec *dec = NULL;

  stream_index = av_find_best_stream(fmt_ctx, type, -1, -1, NULL, 0);
  if (stream_index < 0) {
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
    if (avcodec_open2(*dec_ctx, dec, NULL) < 0) {
      RETURN_STATUS_UNEXPECTED("VideoClips: failed to open codec.");
    }
  }
  *stream_idx = stream_index;
  return Status::OK();
}

Status ReadVideoTimestamps(const std::string &filename, std::shared_ptr<Tensor> *video_pts, int32_t *video_fps) {
  AVFormatContext *fmt_ctx = NULL;
  AVCodecContext *video_dec_ctx = NULL;
  AVFrame *frame = NULL;
  AVPacket *pkt = NULL;
  int32_t video_stream_idx = -1;
  if ((avformat_open_input(&fmt_ctx, filename.c_str(), NULL, NULL)) < 0) {
    RETURN_STATUS_UNEXPECTED("VideoClips: failed to open file: " + filename);
  }
  if (avformat_find_stream_info(fmt_ctx, NULL) < 0) {
    avformat_close_input(&fmt_ctx);
    RETURN_STATUS_UNEXPECTED("VideoClips: failed to find stream: " + filename);
  }
  RETURN_IF_NOT_OK(OpenCodecContext(&video_stream_idx, &video_dec_ctx, fmt_ctx, AVMEDIA_TYPE_VIDEO));
  AVStream *stream = fmt_ctx->streams[video_stream_idx];
  *video_fps = static_cast<int32_t>(stream->avg_frame_rate.num / stream->avg_frame_rate.den);
  pkt = av_packet_alloc();
  frame = av_frame_alloc();
  std::vector<int64_t> pts_vec;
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
          if (ret == AVERROR_EOF || ret == AVERROR(EAGAIN)) break;
        }
        pts_vec.push_back(static_cast<int64_t>(frame->pts));
        av_frame_unref(frame);
      }
    }
    av_packet_unref(pkt);
  }

  // flush
  ret = avcodec_send_packet(video_dec_ctx, NULL);
  if (ret < 0) {
    RETURN_STATUS_UNEXPECTED("VideoClips: failed to receive packet.");
  }
  while (ret >= 0) {
    ret = avcodec_receive_frame(video_dec_ctx, frame);
    if (ret < 0) {
      if (ret == AVERROR_EOF || ret == AVERROR(EAGAIN))
        break;
      else
        RETURN_STATUS_UNEXPECTED("VideoClips: failed to receive frame.");
    }
    if (video_dec_ctx->codec->type == AVMEDIA_TYPE_VIDEO) {
      pts_vec.push_back(static_cast<int64_t>(frame->pts));
    }
    av_frame_unref(frame);
  }

  avcodec_free_context(&video_dec_ctx);
  avformat_close_input(&fmt_ctx);
  av_packet_free(&pkt);
  av_frame_free(&frame);
  RETURN_IF_NOT_OK(Tensor::CreateFromVector(pts_vec, video_pts));
  return Status::OK();
}

Status TransImageSize(int32_t src_width, int32_t src_height, int32_t video_width, int32_t video_height,
                      int32_t video_min_dimension, int32_t video_max_dimension, int32_t *dst_width,
                      int32_t *dst_height) {
  CHECK_FAIL_RETURN_UNEXPECTED(src_width > 0, "VideoClips: the video frames width must be greater than 0.");
  CHECK_FAIL_RETURN_UNEXPECTED(src_height > 0, "VideoClips: the video frames height must be greater than 0.");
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
    RETURN_STATUS_UNEXPECTED("VideoClips: got error video size.");
  }
  return Status::OK();
}

void PtsConvert(int64_t pts, const AVRational &timebase_from, const AVRational &timebase_to, bool round_up,
                int64_t *new_pts) {
  double src_pts = static_cast<double>(pts) * av_q2d(timebase_from) / (av_q2d(timebase_to));
  if (round_up) {
    *new_pts = ceil(src_pts);
  } else {
    *new_pts = floor(src_pts);
  }
}

void TransPtsRange(const std::vector<int64_t> &video_pts_range, const AVRational &video_time_base,
                   const AVRational &audio_time_base, std::vector<int64_t> *audio_pts_range) {
  int64_t video_start_pts = video_pts_range.at(0);
  int64_t video_end_pts = video_pts_range.at(1);
  int64_t audio_start_pts = 0;
  int64_t audio_end_pts = 0;
  PtsConvert(video_start_pts, video_time_base, audio_time_base, false, &audio_start_pts);
  PtsConvert(video_end_pts, video_time_base, audio_time_base, true, &audio_end_pts);
  audio_pts_range->push_back(audio_start_pts);
  audio_pts_range->push_back(audio_end_pts);
}

Status ReadVideoFromFile(const std::string &filename, int32_t video_width, int32_t video_height,
                         int32_t video_min_dimension, int32_t video_max_dimension,
                         const std::vector<int64_t> &video_pts_range, int32_t audio_samples, int32_t audio_channels,
                         std::shared_ptr<Tensor> *video, std::shared_ptr<Tensor> *audio,
                         std::map<std::string, int32_t> *info) {
  CHECK_FAIL_RETURN_UNEXPECTED(audio_channels > 0,
                               "VideoClips: the destination audio channels must be greater than 0.");
  AVFormatContext *fmt_ctx = NULL;
  AVCodecContext *video_dec_ctx = NULL;
  AVCodecContext *audio_dec_ctx = NULL;
  AVPacket *pkt = NULL;
  if (avformat_open_input(&fmt_ctx, filename.c_str(), NULL, NULL) < 0) {
    RETURN_STATUS_UNEXPECTED("VideoClips: failed to open file: " + filename);
  }
  if (avformat_find_stream_info(fmt_ctx, NULL) < 0) {
    RETURN_STATUS_UNEXPECTED("VideoClips: failed to find stream: " + filename);
  }

  int32_t video_stream_idx = -1;
  int32_t audio_stream_idx = -1;
  RETURN_IF_NOT_OK(OpenCodecContext(&video_stream_idx, &video_dec_ctx, fmt_ctx, AVMEDIA_TYPE_VIDEO));
  RETURN_IF_NOT_OK(OpenCodecContext(&audio_stream_idx, &audio_dec_ctx, fmt_ctx, AVMEDIA_TYPE_AUDIO));
  std::vector<int64_t> audio_pts_range = {};
  if (audio_stream_idx != -1) {
    info->insert(std::pair<std::string, int32_t>("audio_fps", audio_samples));
    AVRational video_time_base = fmt_ctx->streams[video_stream_idx]->time_base;
    AVRational audio_time_base = fmt_ctx->streams[audio_stream_idx]->time_base;
    TransPtsRange(video_pts_range, video_time_base, audio_time_base, &audio_pts_range);
  }
  AVStream *stream = fmt_ctx->streams[video_stream_idx];
  int32_t video_fps = static_cast<int32_t>(av_q2d(stream->time_base));
  info->insert(std::pair<std::string, int32_t>("video_fps", video_fps));
  int32_t src_width = static_cast<int32_t>(stream->codecpar->width);
  int32_t src_height = static_cast<int32_t>(stream->codecpar->height);
  int32_t dst_width = 0;
  int32_t dst_height = 0;
  RETURN_IF_NOT_OK(TransImageSize(src_width, src_height, video_width, video_height, video_min_dimension,
                                  video_max_dimension, &dst_width, &dst_height));

  std::vector<std::shared_ptr<Tensor>> video_vec;
  std::vector<std::shared_ptr<Tensor>> audio_vec;
  pkt = av_packet_alloc();
  while (av_read_frame(fmt_ctx, pkt) >= 0) {
    std::shared_ptr<Tensor> frame_tensor;
    Status ret = Status::OK();
    if (pkt->stream_index == video_stream_idx) {
      ret = DecodePacket(video_dec_ctx, pkt, &frame_tensor, video_pts_range, dst_width, dst_height, audio_samples,
                         audio_channels);
      if (frame_tensor) video_vec.emplace_back(frame_tensor);
    } else if (pkt->stream_index == audio_stream_idx && audio_stream_idx != -1) {
      ret = DecodePacket(audio_dec_ctx, pkt, &frame_tensor, audio_pts_range, dst_width, dst_height, audio_samples,
                         audio_channels);
      if (frame_tensor) audio_vec.emplace_back(frame_tensor);
    }
    if (pkt) av_packet_unref(pkt);
    if (ret.IsError()) {
      break;
    }
  }
  avcodec_free_context(&video_dec_ctx);
  avcodec_free_context(&audio_dec_ctx);
  avformat_close_input(&fmt_ctx);
  av_packet_free(&pkt);

  TensorShape video_shape({static_cast<int32_t>(video_vec.size()), video_height, video_width, 3});
  TensorShape audio_shape({static_cast<int32_t>(audio_vec.size()), audio_channels,
                           static_cast<int32_t>(audio_vec.at(0)->Size() / audio_channels)});
  RETURN_IF_NOT_OK(Tensor::CreateEmpty(video_shape, DataType(DataType::DE_UINT8), video));
  RETURN_IF_NOT_OK(Tensor::CreateEmpty(audio_shape, DataType(DataType::DE_FLOAT32), audio));
  for (int i = 0; i < video_vec.size(); i++) {
    RETURN_IF_NOT_OK((*video)->InsertTensor({i}, video_vec.at(i)));
  }
  for (int i = 0; i < audio_vec.size(); i++) {
    RETURN_IF_NOT_OK((*audio)->InsertTensor({i}, audio_vec.at(i)));
  }
  return Status::OK();
}

Status VideoClips::ComputeClipsForVideo(const std::shared_ptr<Tensor> &video_pts, int32_t num_frames, int32_t step,
                                        int32_t fps, int32_t frame_rate, std::shared_ptr<Tensor> *clips,
                                        std::shared_ptr<Tensor> *idxs) {
  // If for some reason the video doesn't have fps set the fps to 1. The value doesn't matter, because video_pts is
  // empty anyway.
  CHECK_FAIL_RETURN_UNEXPECTED(num_frames > 0, "VideoClips: frame number im clip must be greater than 0.");
  CHECK_FAIL_RETURN_UNEXPECTED(step > 0, "VideoClips: frame number between clips must be greater than 0.");
  if (fps == 0) {
    fps = 1;
  }
  if (std::isnan(frame_rate)) {
    frame_rate = fps;
  }
  double total_frames = static_cast<double>(video_pts->Size()) * (static_cast<double>(frame_rate) / fps);
  std::vector<int64_t> resample_idxs;
  RETURN_IF_NOT_OK(VideoClips::ResampleVideoIdx_(static_cast<int>(total_frames), fps, frame_rate, &resample_idxs));
  std::vector<int64_t>::iterator idxs_iter = resample_idxs.begin();
  std::vector<int64_t> resample_video_pts;
  int64_t pts = 0;
  for (; idxs_iter != resample_idxs.end(); ++idxs_iter) {
    RETURN_IF_NOT_OK(video_pts->GetItemAt<int64_t>(&pts, {*idxs_iter}));
    resample_video_pts.push_back(pts);
  }

  int32_t clip_num = 0;
  for (int i = 0; i < resample_video_pts.size(); i += step) {
    if (resample_video_pts.size() - i < num_frames) {
      break;
    }
    clip_num++;
  }
  assert(clip_num > 0);

  RETURN_IF_NOT_OK(Tensor::CreateEmpty(TensorShape({clip_num, num_frames}), DataType(DataType::DE_INT64), clips));
  RETURN_IF_NOT_OK(Tensor::CreateEmpty(TensorShape({clip_num, num_frames}), DataType(DataType::DE_INT64), idxs));
  int32_t clip_idx = 0;
  int32_t frame_idx = 0;
  for (int i = 0; i < resample_video_pts.size(); i++) {
    RETURN_IF_NOT_OK((*clips)->SetItemAt<int64_t>({clip_idx, frame_idx}, resample_video_pts.at(i)));
    RETURN_IF_NOT_OK((*idxs)->SetItemAt<int64_t>({clip_idx, frame_idx}, resample_idxs.at(i)));
    frame_idx++;
    if (frame_idx % num_frames == 0) {
      clip_idx++;
      frame_idx = 0;
      i = i + step - num_frames;
      if (clip_idx >= clip_num) {
        break;
      }
    }
  }
  return Status::OK();
}

Status VideoClips::ComputeClips(int32_t num_frames, int32_t step,
                                int32_t frame_rate = std::numeric_limits<int32_t>::quiet_NaN()) {
  frame_rate_ = frame_rate;
  std::shared_ptr<Tensor> clips;
  std::shared_ptr<Tensor> idxs;
  for (int32_t i = 0; i < video_fps_.size(); i++) {
    RETURN_IF_NOT_OK(VideoClips::ComputeClipsForVideo(video_pts_.at(i), num_frames, step, video_fps_.at(i), frame_rate,
                                                      &clips, &idxs));
    clips_.push_back(clips);
    resampling_idxs_.push_back(idxs);
  }
  int32_t cumsum = 0;
  for (int32_t i = 0; i < clips_.size(); i++) {
    cumsum += clips_.at(i)->Size();
    cumulative_sizes_.push_back(cumsum);
  }
  return Status::OK();
}

Status VideoClips::NumVideos(int32_t *num) {
  *num = video_paths_.size();
  return Status::OK();
}

Status VideoClips::NumClips(int32_t *num) {
  *num = cumulative_sizes_.at(cumulative_sizes_.size() - 1);
  return Status::OK();
}

Status VideoClips::GetClipLocation(int32_t idx, int32_t *video_idx, int32_t *clip_idx) {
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

Status VideoClips::ResampleVideoIdx_(int64_t num_frames, int32_t original_fps, int32_t new_fps,
                                     std::vector<int64_t> *idxs) {
  CHECK_FAIL_RETURN_UNEXPECTED(new_fps > 0, "VideoClips: the new frame rate must be greater than 0.");
  double step = static_cast<double>(original_fps) / new_fps;
  for (int32_t i = 0; i < num_frames; i++) {
    double idx = i * step;
    idxs->push_back(static_cast<int64_t>(idx));
  }
  return Status::OK();
}

Status VideoClips::ComputeFramePts_() {
  std::shared_ptr<Tensor> pts;
  int32_t video_fps = 0;
  for (int32_t i = 0; i < video_paths_.size(); i++) {
    RETURN_IF_NOT_OK(ReadVideoTimestamps(video_paths_.at(i), &pts, &video_fps));
    video_pts_.emplace_back(pts);
    video_fps_.emplace_back(video_fps);
  }
  return Status::OK();
}

Status VideoClips::InitFromMetadata_(const std::map<std::string, std::any> &metadata) {
  if (!metadata.empty()) {
    std::vector<std::string> video_paths;
    std::vector<int32_t> video_fps;
    std::vector<std::shared_ptr<Tensor>> video_pts;
    for (auto md : metadata) {
      if ((strcmp(md.first.c_str(), "video_paths")) == 0) {
        video_paths = std::any_cast<std::vector<std::string>>(md.second);
      } else if ((strcmp(md.first.c_str(), "video_fps")) == 0) {
        video_fps = std::any_cast<std::vector<int32_t>>(md.second);
      } else if ((strcmp(md.first.c_str(), "video_pts")) == 0) {
        video_pts = std::any_cast<std::vector<std::shared_ptr<Tensor>>>(md.second);
      }
    }
    video_paths_ = video_paths;
    CHECK_FAIL_RETURN_UNEXPECTED(video_paths_.size() == video_pts.size(),
                                 "VideoClips: the number of video paths and the number of video pts are not equal.");
    video_pts_ = video_pts;
    CHECK_FAIL_RETURN_UNEXPECTED(video_paths_.size() == video_fps.size(),
                                 "VideoClips: the number of video paths and the number of video fps are not equal.");
    video_fps_ = video_fps;
  }
  return Status::OK();
}

Status VideoClips::GetClip(int32_t idx, std::shared_ptr<Tensor> *video, std::shared_ptr<Tensor> *audio,
                           std::map<std::string, int32_t> *info, int32_t *video_idx) {
  int32_t clips_num;
  RETURN_IF_NOT_OK(VideoClips::NumClips(&clips_num));
  if (idx >= clips_num) {
    RETURN_STATUS_UNEXPECTED("VideoClips: Index " + std::to_string(idx) + " out of range (" +
                             std::to_string(clips_num) + " number of clips).");
  }
  int32_t clip_idx;
  RETURN_IF_NOT_OK(VideoClips::GetClipLocation(idx, video_idx, &clip_idx));
  std::string video_path = video_paths_.at(*video_idx);
  std::shared_ptr<Tensor> clips = clips_.at(*video_idx);

  int64_t video_start_pts = 0;
  int64_t video_end_pts = 0;
  RETURN_IF_NOT_OK(clips->GetItemAt<int64_t>(&video_start_pts, {clip_idx, 0}));
  RETURN_IF_NOT_OK(clips->GetItemAt<int64_t>(&video_end_pts, {clip_idx, clip_length_in_frames_ - 1}));
  std::vector<int64_t> video_pts_range({video_start_pts, video_end_pts});
  RETURN_IF_NOT_OK(ReadVideoFromFile(video_path, video_width_, video_height_, video_min_dimension_,
                                     video_max_dimension_, video_pts_range, audio_samples_, audio_channels_, video,
                                     audio, info));
  if (!std::isnan(frame_rate_)) {
    std::shared_ptr<Tensor> resample_frame;
    std::shared_ptr<Tensor> resampling_idx;
    std::vector<SliceOption> resample_options = {SliceOption(std::vector<dsize_t>({clip_idx}))};
    RETURN_IF_NOT_OK((resampling_idxs_.at(*video_idx))->Slice(&resampling_idx, resample_options));
    auto iter = resampling_idx->begin<int64_t>();
    int64_t resample_base = *iter;
    std::vector<dsize_t> slice_vec;
    for (; iter != resampling_idx->end<int64_t>(); iter++) {
      slice_vec.push_back((*iter) - resample_base);
    }

    std::vector<SliceOption> slice_options = {SliceOption(slice_vec)};
    RETURN_IF_NOT_OK((*video)->Slice(&resample_frame, slice_options));
    *video = resample_frame;
    info->insert(std::pair<std::string, int32_t>("video_fps", frame_rate_));
  }
  assert((*video)->shape()[0] == clip_length_in_frames_);
  return Status::OK();
}

Status VideoClips::BuildFromVector(const std::vector<std::string> &video_paths, int32_t clip_length_in_frames,
                                   int32_t frames_between_clips, int32_t frame_rate,
                                   const std::map<std::string, std::any> &precomputed_metadata, int32_t num_workers,
                                   int32_t video_width, int32_t video_height, int32_t video_min_dimension,
                                   int32_t video_max_dimension, int32_t audio_samples, int32_t audio_channels,
                                   std::shared_ptr<VideoClips> *video_clips) {
  *video_clips = std::make_shared<VideoClips>(video_paths, clip_length_in_frames, frames_between_clips, frame_rate,
                                              precomputed_metadata, num_workers, video_width, video_height,
                                              video_min_dimension, video_max_dimension, audio_samples, audio_channels);
  return Status::OK();
}
}  // namespace dataset
}  // namespace mindspore
#endif
