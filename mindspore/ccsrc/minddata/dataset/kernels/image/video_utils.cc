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
#include "minddata/dataset/kernels/image/video_utils.h"

#if (defined(ENABLE_MINDDATA) && !defined(_WIN32) && !defined(_WIN64) && !defined(__APPLE__))
#ifdef __cplusplus
extern "C" {
#endif
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#ifdef __cplusplus
};
#endif
#endif

#include "utils/file_utils.h"

namespace mindspore {
namespace dataset {
#if (defined(ENABLE_MINDDATA) && !defined(_WIN32) && !defined(_WIN64) && !defined(__APPLE__))
struct MediaContainer {
  AVCodecContext *codec_context = nullptr;

  AVFrame *frame = nullptr;
  int64_t frame_number = 0;
  float frame_rate = 1.0;

  AVStream *stream = nullptr;
  int stream_index = -1;

  float time_base = 1.0;
  int timestamp_increment = 1;

  int64_t current_pts = 0;

  // for the calculation of current_pts
  int adjust_pts_flag = 0;

  ~MediaContainer() {
    if (codec_context) {
      avcodec_free_context(&codec_context);
      codec_context = nullptr;
    }

    if (frame) {
      av_frame_free(&frame);
      frame = nullptr;
    }
  }
};

struct AudioVisual {
  AVFormatContext *avformat = nullptr;
  AVPacket *packet = nullptr;

  // for visual
  struct MediaContainer visual;

  // for debug and the log_level of FFMPEG
  int av_log_level = AV_LOG_FATAL;

  ~AudioVisual() {
    if (packet) {
      av_packet_free(&packet);
      packet = nullptr;
    }

    if (avformat) {
      avformat_close_input(&avformat);
      avformat = nullptr;
    }
  }
};

// Check the filename and open it by FFMPEG
Status AVOpenFile(const std::string &filename, struct AudioVisual *avinfo) {
  std::string err_msg;
  // check the input parameter: filename
  auto realpath = FileUtils::GetRealPath(filename.c_str());
  if (!realpath.has_value()) {
    err_msg = "Invalid file path, " + filename + " does not exist.";
    RETURN_STATUS_UNEXPECTED(err_msg);
  }
  struct stat sb;
  stat(realpath.value().c_str(), &sb);
  if (S_ISREG(sb.st_mode) == 0) {
    err_msg = "Invalid file path, " + filename + " is not a regular file.";
    RETURN_STATUS_UNEXPECTED(err_msg);
  }
  if (sb.st_size <= 0) {
    err_msg = filename + " has invalid file size " + std::to_string(sb.st_size);
    RETURN_STATUS_UNEXPECTED(err_msg);
  }

  // Allocate the avformat
  avinfo->avformat = avformat_alloc_context();
  if (avinfo->avformat == nullptr) {
    err_msg = "Failed to call avformat_alloc_context().";
    RETURN_STATUS_UNEXPECTED(err_msg);
  }
  // Set the flags so that it will discard corrupt frames
  avinfo->avformat->flags |= AVFMT_FLAG_DISCARD_CORRUPT;

  // Open the video file.
  if (avformat_open_input(&(avinfo->avformat), realpath.value().c_str(), nullptr, nullptr) < 0) {
    err_msg = "Failed to open the file " + filename + ".";
    RETURN_STATUS_UNEXPECTED(err_msg);
  }

  // Find all the streams
  if (avformat_find_stream_info(avinfo->avformat, nullptr) < 0) {
    err_msg = "Failed to find stream information.";
    RETURN_STATUS_UNEXPECTED(err_msg);
  }

  return Status::OK();
}

// Find one visual stream
int AVFindVisualStream(struct AudioVisual *avinfo) {
  int stream_index = av_find_best_stream(avinfo->avformat, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
  if (stream_index >= 0 && stream_index < avinfo->avformat->nb_streams) {
    avinfo->visual.stream_index = stream_index;
    avinfo->visual.stream = avinfo->avformat->streams[stream_index];
  }
  return stream_index;
}

// Check and convert AVRational to float for the time_base
Status AVCalculateVisualTimeBase(struct AudioVisual *avinfo) {
  if (avinfo->visual.stream->time_base.den > 0) {
    avinfo->visual.time_base = static_cast<float>(av_q2d(avinfo->visual.stream->time_base));
    return Status::OK();
  }
  RETURN_STATUS_UNEXPECTED("Failed to calculate the visual time base.");
}

// Check and calculate the frame rate
Status AVCalculateVisualFrameRate(struct AudioVisual *avinfo) {
  AVStream *stream = avinfo->visual.stream;
  if (stream->avg_frame_rate.den > 0) {
    avinfo->visual.frame_rate = static_cast<float>(av_q2d(stream->avg_frame_rate));
  } else {
    if (stream->time_base.den > 0 && stream->time_base.num > 0) {
      // use the time_base to calculate the frame_rate
      // frame_rate = 1.0 / time_base = time_base.den / time_base.num
      stream->avg_frame_rate.num = stream->time_base.den;
      stream->avg_frame_rate.den = stream->time_base.num;
      avinfo->visual.frame_rate = static_cast<float>(stream->time_base.den / stream->time_base.num);
    } else {
      RETURN_STATUS_UNEXPECTED("Failed to calculate the visual frame rate.");
    }
  }
  return Status::OK();
}

// Check whether the extradata contains search_string
bool FindStringInCodecContextExtradata(const AVCodecContext *codec_context, const char *search_string) {
  int extradata_size = codec_context->extradata_size;
  if (extradata_size <= 0) {
    return false;
  }

  int i;
  int len = strlen(search_string);

  // Locate the start position of the last string in extradata
  for (i = extradata_size - len; i > 0; i--) {
    if (codec_context->extradata[i - 1] == 0) {
      break;
    }
  }

  if (strstr((const char *)(&(codec_context->extradata[i])), search_string)) {
    return true;
  }
  return false;
}

// Open the coder or decoder for the stream
Status AVOpenStreamCodecContext(struct MediaContainer *container, bool enable_thread_frame, bool enable_fast) {
  AVStream *stream = container->stream;
  AVCodecID codec_id = stream->codecpar->codec_id;
  std::string err_msg;
  if (codec_id == AV_CODEC_ID_NONE) {
    err_msg = "Failed to support AV_CODEC_ID_NONE.";
    RETURN_STATUS_UNEXPECTED(err_msg);
  }

  const AVCodec *codec = avcodec_find_decoder(codec_id);
  if (codec == nullptr) {
    err_msg = "Failed to find a proper codec for " + std::string(avcodec_get_name(codec_id));
    RETURN_STATUS_UNEXPECTED(err_msg);
  }

  AVCodecContext *codec_context = avcodec_alloc_context3(codec);
  if (codec_context == nullptr) {
    err_msg = "Failed to allocate the " + std::string(codec->name);
    RETURN_STATUS_UNEXPECTED(err_msg);
  }

  // Set the codec's parameters according to the stream
  if (stream->codecpar == nullptr) {
    err_msg = "The stream->codepar is nullptr";
    RETURN_STATUS_UNEXPECTED(err_msg);
  }
  if (avcodec_parameters_to_context(codec_context, stream->codecpar) < 0) {
    err_msg = "Failed to set the parameters of " + std::string(codec->name);
    RETURN_STATUS_UNEXPECTED(err_msg);
  }
  container->codec_context = codec_context;

  // thread_count = 0 means automatically.
  codec_context->thread_count = 0;
  codec_context->thread_type = FF_THREAD_SLICE;
  if (enable_thread_frame == true && (codec->capabilities & AV_CODEC_CAP_FRAME_THREADS) > 0) {
    if (stream->nb_frames > 1) {
      codec_context->thread_type |= FF_THREAD_FRAME;
    }
  }

  // Some decoders need unaligned memory access
  codec_context->flags |= AV_CODEC_FLAG_UNALIGNED;
  if (enable_fast == true) {
    codec_context->flags2 |= AV_CODEC_FLAG2_FAST;
  }

  // Open the codec
  codec_context->pkt_timebase = codec_context->time_base;
  if (avcodec_open2(codec_context, codec, nullptr) < 0) {
    err_msg = "Failed to open the codec " + std::string(codec->name);
    RETURN_STATUS_UNEXPECTED(err_msg);
  }

  return Status::OK();
}

// Allocate a packet and check it is not nullptr
Status AVPacketAllocate(struct AudioVisual *avinfo) {
  if (avinfo->packet == nullptr) {
    avinfo->packet = av_packet_alloc();
    if (avinfo->packet == nullptr) {
      RETURN_STATUS_UNEXPECTED("Failed to allocate packet.");
    }
  }
  return Status::OK();
}

// Allocate a frame and check it is not nullptr
Status AVFrameAllocate(struct AudioVisual *avinfo, struct MediaContainer *container) {
  if (container->frame == nullptr) {
    container->frame = av_frame_alloc();
    if (container->frame == nullptr) {
      RETURN_STATUS_UNEXPECTED("Failed to allocate visual frame.");
    }
  }
  return Status::OK();
}

// Read the presentation time stamps of a visual stream by decoding each frame
Status AVReadVisualPtsByFrame(struct AudioVisual *avinfo, struct MediaContainer *container,
                              std::vector<int64_t> *pts_int64_vector) {
  int status = 0;
  int64_t frame_number = 0;
  int64_t packet_number = 0;
  AVFormatContext *avformat = avinfo->avformat;
  AVPacket *packet = avinfo->packet;
  int stream_index = container->stream_index;
  AVCodecContext *decoder_context = container->codec_context;
  AVFrame *frame = container->frame;
  int timestamp_increment = container->timestamp_increment;
  char err_buf[AV_ERROR_MAX_STRING_SIZE];
  int64_t pts_number = 0;
  int adjust_pts_flag = 0;
  std::string err_msg;

  // Read a packet
  status = av_read_frame(avformat, packet);
  while (status >= 0) {
    if (packet->stream_index == stream_index) {
      // Send it to decoder
      status = avcodec_send_packet(decoder_context, packet);
      if (status < 0) {
        // The decoder failed to receive the packet
        av_make_error_string(err_buf, AV_ERROR_MAX_STRING_SIZE, status);
        err_msg = "Failed to receive packet " + std::to_string(packet_number) + ". ";
        err_msg += std::string(err_buf);
        RETURN_STATUS_UNEXPECTED(err_msg);
      }
      while (status >= 0) {
        // Read a frame from the decoder
        status = avcodec_receive_frame(decoder_context, frame);
        if (status < 0) {
          if (status != AVERROR_EOF && status != AVERROR(EAGAIN)) {
            // Failed to receive frame from the decoder
            av_make_error_string(err_buf, AV_ERROR_MAX_STRING_SIZE, status);
            err_msg = "Failed to receive frame " + std::to_string(frame_number) + ". ";
            err_msg += std::string(err_buf);
            RETURN_STATUS_UNEXPECTED(err_msg);
          }
          break;
        }
        // frame_number = 0 is the first frame
        // frame_number = 1 is the second frame
        // check whether the pts_number should be adjusted
        // for example
        // the frame_number       :  0, 1, 2, 3, 4, ...
        // the frame->pkt_dts     :  2, 3, 4, 5, 6, ...
        // should be adjusted to  :  1, 2, 3, 4, 5, ... when frame->pkt_dts == frame->coded_picture_number
        //                        :  1, 3, 4, 5, 6, ... when frame->pkt_dts != frame->coded_picture_number
        // the adjust method is let it - 1 from the second frame
        // we check the condition on the second frame, the first frame will be adjusted directly
        // The condition can be described as:
        // frame_number == 1 : this is the second frame
        // timestamp_increment == 1 : the timestamp is incremented by 1
        // frame->pts == AV_NOPTS_VALUE : there is no valid pts value
        // frame->pkt_dts == frame->coded_picture_number : the frame->pkt_dts is same as frame->coded_picture_number
        // frame->pkt_dts -1 == frame_number + 1 : when the frame->pkt_dts is 3 for the second frame
        if (frame_number == 1 && timestamp_increment == 1 && frame->pts == AV_NOPTS_VALUE &&
            frame->pkt_dts == frame->coded_picture_number && frame->pkt_dts - 1 == frame_number + 1) {
          adjust_pts_flag = 1;
        }

        pts_number = frame->best_effort_timestamp;
        if (pts_number == AV_NOPTS_VALUE) {
          pts_number = frame_number * timestamp_increment;
        } else {
          if (timestamp_increment == 1) {
            if (frame_number == 0) {
              if (pts_number > 1) {
                pts_number = 1;
              }
            } else {
              if (adjust_pts_flag) {
                pts_number -= 1;
              }
            }
          }
        }
        pts_int64_vector->push_back(pts_number);
        frame_number++;
        av_frame_unref(frame);
      }
    }
    packet_number++;
    av_packet_unref(packet);
    status = av_read_frame(avformat, packet);
  }
  avinfo->visual.current_pts = pts_number;
  avinfo->visual.adjust_pts_flag = adjust_pts_flag;

  return Status::OK();
}

Status AVReadVisualPtsByPacket(struct AudioVisual *avinfo, struct MediaContainer *container,
                               std::vector<int64_t> *pts_int64_vector) {
  int status = 0;
  int64_t packet_number = 0;
  int64_t pts_number = 0;
  std::string err_msg;

  AVFormatContext *avformat = avinfo->avformat;
  AVPacket *packet = avinfo->packet;
  int stream_index = container->stream_index;

  status = av_read_frame(avformat, packet);
  while (status >= 0) {
    if (packet->stream_index == stream_index) {
      pts_number = packet->pts;
      // Check the pts_number, make sure it is a valid number
      if (pts_number == AV_NOPTS_VALUE) {
        err_msg = "Failed to skip frame because there is no pts value for packet " + std::to_string(packet_number);
        RETURN_STATUS_UNEXPECTED(err_msg);
      }
      pts_int64_vector->push_back(pts_number);
    }
    av_packet_unref(packet);
    packet_number++;
    status = av_read_frame(avformat, packet);
  }
  avinfo->visual.current_pts = pts_number;
  return Status::OK();
}

// Flush the decoder and read it's pts
Status AVReadVisualPtsFlushDecoder(struct AudioVisual *avinfo, struct MediaContainer *container,
                                   std::vector<int64_t> *pts_int64_vector) {
  int status;
  std::string err_msg;

  int64_t *pts_number = &(avinfo->visual.current_pts);

  AVCodecContext *decoder_context = container->codec_context;
  AVFrame *frame = container->frame;
  int timestamp_increment = container->timestamp_increment;

  status = avcodec_send_packet(decoder_context, nullptr);

  while (status >= 0) {
    status = avcodec_receive_frame(decoder_context, frame);
    if (status < 0) {
      if (status != AVERROR_EOF && status != AVERROR(EAGAIN)) {
        err_msg = "Failed to receive frame during the flushing of the decoders.";
        RETURN_STATUS_UNEXPECTED(err_msg);
      }
      break;
    }
    if (frame->best_effort_timestamp != AV_NOPTS_VALUE) {
      *pts_number = frame->best_effort_timestamp;
    } else {
      *pts_number += timestamp_increment;
    }
    pts_int64_vector->push_back(*pts_number);
    av_frame_unref(frame);
  }
  return Status::OK();
}

Status AVReadVisualPts(struct AudioVisual *avinfo, std::vector<int64_t> *pts_int64_vector, float *video_fps,
                       float *time_base) {
  // Calculate the time_base
  RETURN_IF_NOT_OK(AVCalculateVisualTimeBase(avinfo));
  *time_base = avinfo->visual.time_base;

  // Calculate the frame_rate
  RETURN_IF_NOT_OK(AVCalculateVisualFrameRate(avinfo));
  *video_fps = avinfo->visual.frame_rate;

  // Calculate the timestampe_increment
  AVStream *stream = avinfo->visual.stream;
  int timestamp_increment =
    (stream->time_base.den * stream->avg_frame_rate.den) / (stream->time_base.num * stream->avg_frame_rate.num);
  avinfo->visual.timestamp_increment = timestamp_increment;

  bool skip_frame = FindStringInCodecContextExtradata(avinfo->visual.codec_context, "Lavc");
  if (skip_frame) {
    RETURN_IF_NOT_OK(AVReadVisualPtsByPacket(avinfo, &(avinfo->visual), pts_int64_vector));
  } else {
    RETURN_IF_NOT_OK(AVReadVisualPtsByFrame(avinfo, &(avinfo->visual), pts_int64_vector));
  }

  // Flush the decoders
  return AVReadVisualPtsFlushDecoder(avinfo, &(avinfo->visual), pts_int64_vector);
}

Status ReadVideoTimestamps(const std::string &filename, std::vector<int64_t> *pts_int64_vector, float *video_fps,
                           float *time_base, const std::string &pts_unit) {
  // check the output parameters
  RETURN_UNEXPECTED_IF_NULL(pts_int64_vector);
  RETURN_UNEXPECTED_IF_NULL(video_fps);
  RETURN_UNEXPECTED_IF_NULL(time_base);

  std::string err_msg = "";

  // check the input parameter: pts_unit
  if (pts_unit != "pts" && pts_unit != "sec") {
    err_msg = "ReadVideoTimestamps: Not supported pts_unit for " + pts_unit;
    RETURN_STATUS_UNEXPECTED(err_msg);
  }

  // set default outputs
  // when there is not any video stream, assume the video_fps and time_base are both 1.0
  *video_fps = 1.0;
  *time_base = 1.0;

  struct AudioVisual avinfo;
  av_log_set_level(avinfo.av_log_level);
  // check the input parameter filename and open it
  RETURN_IF_NOT_OK(AVOpenFile(filename, &avinfo));

  int video_stream_index = AVFindVisualStream(&avinfo);
  if (video_stream_index < 0) {
    return Status::OK();
  }

  // Allocate the packet
  RETURN_IF_NOT_OK(AVPacketAllocate(&avinfo));

  // Allocate the frames
  RETURN_IF_NOT_OK(AVFrameAllocate(&avinfo, &avinfo.visual));

  // Open the decoder for the visual
  RETURN_IF_NOT_OK(AVOpenStreamCodecContext(&avinfo.visual, false, true));

  return AVReadVisualPts(&avinfo, pts_int64_vector, video_fps, time_base);
}
#else
Status ReadVideoTimestamps(const std::string &filename, std::vector<int64_t> *pts_int64_vector, float *video_fps,
                           float *time_base, const std::string &pts_unit) {
  std::string err_msg = "ReadVideoTimestamps is not supported.";
  return Status(StatusCode::kMDNotImplementedYet, err_msg);
}
#endif
}  // namespace dataset
}  // namespace mindspore
