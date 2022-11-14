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
#include "minddata/dataset/kernels/image/image_utils.h"
#include "minddata/dataset/kernels/image/video_utils.h"
#if (defined(ENABLE_MINDDATA) && !defined(_WIN32) && !defined(_WIN64) && !defined(__APPLE__))
#ifdef __cplusplus
extern "C" {
#endif
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
#include <libswscale/swscale.h>
#include <libswresample/swresample.h>
#ifdef __cplusplus
};
#endif
#endif
#include <algorithm>
#include <fstream>
#include <limits>
#include <string>
#include <vector>
#include <stdexcept>
#include "utils/file_utils.h"
#include "utils/ms_utils.h"
#include "minddata/dataset/core/cv_tensor.h"
#include "minddata/dataset/core/tensor.h"
#include "minddata/dataset/core/tensor_shape.h"
#include "minddata/dataset/include/dataset/constants.h"

namespace mindspore {
namespace dataset {
#if (defined(ENABLE_MINDDATA) && !defined(_WIN32) && !defined(_WIN64) && !defined(__APPLE__))
struct MediaContainer {
  int channels = 1;

  AVCodecContext *codec_context = nullptr;

  AVFrame *frame = nullptr;
  int64_t frame_number = 0;
  float frame_rate = 1.0;
  int64_t samples_count = 0;

  AVStream *stream = nullptr;
  int stream_index = -1;

  float time_base = 1.0;
  int timestamp_increment = 1;

  // start_frame_number: the frame number corresponding to the start_pts
  int64_t start_frame_number = 0;
  int64_t start_pts = 0;

  // end_frame_number: the frame number corresponding to the end_pts
  int64_t end_frame_number = 0;
  int64_t end_pts = 0;

  int64_t current_pts = 0;

  // for the calculation of current_pts
  int adjust_pts_flag = 0;

  // for the conversion of frames
  int conversion_flags = 0;
};

struct AudioVisual {
  std::string filename;

  AVFormatContext *avformat = nullptr;
  AVPacket *packet = nullptr;

  // for audio
  struct MediaContainer audio;
  int sample_rate = 1;
  int64_t nb_samples = 0;
  AVSampleFormat sample_format = AV_SAMPLE_FMT_NONE;
  std::vector<std::vector<float>> audio_float_vector;
  std::vector<std::vector<int16_t>> audio_int16_vector;
  SwrContext *audio_conversion = nullptr;

  // for visual
  struct MediaContainer visual;
  int image_height = 1;
  int image_width = 1;
  std::map<int64_t, std::shared_ptr<Tensor>> map_visual_tensor;
  SwsContext *visual_conversion = nullptr;
  uint8_t *visual_aligned_buffer[kMaxImageChannel] = {nullptr, nullptr, nullptr, nullptr};
  int visual_aligned_linesize[kMaxImageChannel] = {0, 0, 0, 0};
  uint8_t *visual_unaligned_buffer = nullptr;

  // for debug and the log_level of FFMPEG
  int av_log_level = AV_LOG_FATAL;
};

// Release the FFMPEG resources
void AVReleaseContainer(struct MediaContainer *container) {
  if (container->codec_context) {
    avcodec_free_context(&(container->codec_context));
    container->codec_context = nullptr;
  }

  if (container->frame) {
    av_frame_free(&(container->frame));
    container->frame = nullptr;
  }
}

// Release the AudioVisual resources
void AVReleaseResources(struct AudioVisual *avinfo) {
  if (avinfo->packet) {
    av_packet_free(&(avinfo->packet));
    avinfo->packet = nullptr;
  }

  if (avinfo->audio_conversion) {
    swr_free(&(avinfo->audio_conversion));
    avinfo->audio_conversion = nullptr;
  }

  AVReleaseContainer(&(avinfo->audio));

  // Free the allocated memory by swap to an empty.
  std::vector<std::vector<float>>().swap(avinfo->audio_float_vector);
  std::vector<std::vector<int16_t>>().swap(avinfo->audio_int16_vector);
  std::map<int64_t, std::shared_ptr<Tensor>>().swap(avinfo->map_visual_tensor);

  if (avinfo->visual_unaligned_buffer) {
    free(avinfo->visual_unaligned_buffer);
    avinfo->visual_unaligned_buffer = nullptr;
  }

  if (avinfo->visual_aligned_buffer[0]) {
    av_freep(avinfo->visual_aligned_buffer);
    avinfo->visual_aligned_buffer[0] = nullptr;
  }
  if (avinfo->visual_conversion) {
    sws_freeContext(avinfo->visual_conversion);
    avinfo->visual_conversion = nullptr;
  }

  AVReleaseContainer(&(avinfo->visual));

  if (avinfo->avformat) {
    avformat_close_input(&(avinfo->avformat));
    avinfo->avformat = nullptr;
  }
}

// Check the filename and open it by FFMPEG
void AVOpenFile(const std::string &filename, struct AudioVisual *avinfo, std::string *err_msg) {
  // check the input parameter: filename
  auto realpath = FileUtils::GetRealPath(filename.c_str());
  if (!realpath.has_value()) {
    *err_msg = "Invalid file path, " + filename + " does not exist.";
    return;
  }
  struct stat sb;
  stat(realpath.value().c_str(), &sb);
  if (S_ISREG(sb.st_mode) == 0) {
    *err_msg = "Invalid file path, " + filename + " is not a regular file.";
    return;
  }
  if (sb.st_size <= 0) {
    *err_msg = filename + " has invalid file size " + std::to_string(sb.st_size);
    return;
  }

  // Allocate the avformat
  avinfo->avformat = avformat_alloc_context();
  if (avinfo->avformat == nullptr) {
    *err_msg = "Failed to call avformat_alloc_context().";
    return;
  }
  // Set the flags so that it will discard corrupt frames
  avinfo->avformat->flags |= AVFMT_FLAG_DISCARD_CORRUPT;

  // Open the video file.
  if (avformat_open_input(&(avinfo->avformat), realpath.value().c_str(), nullptr, nullptr) < 0) {
    *err_msg = "Failed to open the file " + filename + ".";
    return;
  }

  // Find all the streams
  if (avformat_find_stream_info(avinfo->avformat, nullptr) < 0) {
    *err_msg = "Failed to find stream information.";
    return;
  }

  avinfo->filename = filename;
}

// Find one audio stream
int AVFindAudioStream(struct AudioVisual *avinfo) {
  int stream_index = av_find_best_stream(avinfo->avformat, AVMEDIA_TYPE_AUDIO, -1, -1, nullptr, 0);
  if (stream_index >= 0 && stream_index < avinfo->avformat->nb_streams) {
    avinfo->audio.stream_index = stream_index;
    avinfo->audio.stream = avinfo->avformat->streams[stream_index];
  }
  return stream_index;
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
void AVCalculateAudioTimeBase(struct AudioVisual *avinfo, std::string *err_msg) {
  // Use the time_base of codec_context
  // The time_base of stream is different from that of codec_context
  // The stream->time_base.den is channels * bits * codec_context->time_base.den
  if (avinfo->audio.codec_context->time_base.den > 0) {
    avinfo->audio.time_base = static_cast<float>(av_q2d(avinfo->audio.codec_context->time_base));
    return;
  }
  *err_msg = "Failed to calculate the audio time base.";
  return;
}

// Check and calculate the frame rate
void AVCalculateAudioFrameRate(struct AudioVisual *avinfo, std::string *err_msg) {
  AVStream *stream = avinfo->audio.stream;
  if (stream->avg_frame_rate.den > 0) {
    avinfo->audio.frame_rate = static_cast<float>(av_q2d(stream->avg_frame_rate));
  } else {
    if (stream->time_base.den > 0 && stream->time_base.num > 0) {
      // use the time_base to calculate the frame_rate
      // frame_rate = 1.0 / time_base = time_base.den / time_base.num
      stream->avg_frame_rate.num = stream->time_base.den;
      stream->avg_frame_rate.den = stream->time_base.num;
      avinfo->audio.frame_rate = static_cast<float>(stream->time_base.den / stream->time_base.num);
    } else {
      *err_msg = "Failed to calculate the audio frame rate.";
      return;
    }
  }
}

// Check and convert AVRational to float for the time_base
void AVCalculateVisualTimeBase(struct AudioVisual *avinfo, std::string *err_msg) {
  if (avinfo->visual.stream->time_base.den > 0) {
    avinfo->visual.time_base = static_cast<float>(av_q2d(avinfo->visual.stream->time_base));
  } else {
    *err_msg = "Failed to calculate the visual time base.";
    return;
  }
}

// Check and calculate the frame rate
void AVCalculateVisualFrameRate(struct AudioVisual *avinfo, std::string *err_msg) {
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
      *err_msg = "Failed to calculate the visual frame rate.";
      return;
    }
  }
}

// Check whether the extradata contains search_string
int FindStringInCodecContextExtradata(const AVCodecContext *codec_context, const char *search_string) {
  int extradata_size = codec_context->extradata_size;
  if (extradata_size <= 0) {
    return 0;
  }

  int len = strlen(search_string);
  // Locate the start position of the last string in extradata
  int i;
  for (i = extradata_size - len; i > 0; i--) {
    if (codec_context->extradata[i - 1] == 0) {
      break;
    }
  }

  if (strstr((const char *)(&(codec_context->extradata[i])), search_string)) {
    return 1;
  }
  return 0;
}

// Open the coder or decoder for the stream
AVCodecContext *AVOpenStreamCodecContext(AVStream *stream, std::string *err_msg) {
  AVCodecID codec_id = stream->codecpar->codec_id;
  std::string codec_name = std::string(avcodec_get_name(codec_id));

  const AVCodec *codec = avcodec_find_decoder(codec_id);
  std::string index_str = std::to_string(stream->index);
  if (codec == nullptr) {
    *err_msg = "Failed to find a proper codec for " + codec_name + " on stream " + index_str + ".";
    return nullptr;
  }

  AVCodecContext *codec_context = avcodec_alloc_context3(codec);
  if (codec_context == nullptr) {
    *err_msg = "Failed to allocate the " + codec_name + " context on stream " + index_str + ".";
    return codec_context;
  }

  // Set the codec's parameters according to the stream
  if (avcodec_parameters_to_context(codec_context, stream->codecpar) < 0) {
    *err_msg = "Failed to set the " + codec_name + "'s parameters on stream " + index_str + ".";
    return codec_context;
  }

  // thread_count = 0 means automatically.
  codec_context->thread_count = 0;
  codec_context->thread_type = FF_THREAD_SLICE;

  codec_context->sub_text_format = 0;

  // Some decoders need unaligned memory access
  codec_context->flags |= AV_CODEC_FLAG_UNALIGNED;
  codec_context->flags2 |= AV_CODEC_FLAG2_FAST;

  // Open the codec
  codec_context->pkt_timebase = codec_context->time_base;
  if (avcodec_open2(codec_context, codec, nullptr) < 0) {
    *err_msg = "Failed to open the " + codec_name + " on stream " + index_str + ".";
    return codec_context;
  }
  return codec_context;
}

// Allocate a packet and check it is not nullptr
void AVPacketAllocate(struct AudioVisual *avinfo, std::string *err_msg) {
  if (avinfo->packet == nullptr) {
    avinfo->packet = av_packet_alloc();
    if (avinfo->packet == nullptr) {
      *err_msg = "Failed to allocate packet.";
      return;
    }
  }
}

// Allocate a frame and check it is not nullptr
void AVFrameAllocate(struct AudioVisual *avinfo, struct MediaContainer *container, std::string *err_msg) {
  if (container->frame == nullptr) {
    container->frame = av_frame_alloc();
    if (container->frame == nullptr) {
      *err_msg = "Failed to allocate visual frame.";
      return;
    }
  }
}

int AVDecodeVisualFrame(struct AudioVisual *avinfo, std::shared_ptr<Tensor> *output, std::string *err_msg) {
  int status = 0;
  int channels = avinfo->visual.channels;
  AVFrame *frame = avinfo->visual.frame;

  int width = frame->width;
  int height = frame->height;

  if (width < 1 || width != avinfo->image_width) {
    *err_msg = "Invalid width = " + std::to_string(width);
    return -1;
  }
  if (height < 1 || height != avinfo->image_height) {
    *err_msg = "Invalid height = " + std::to_string(height);
    return -1;
  }

  SwsContext *conversion = avinfo->visual_conversion;
  status = sws_scale(conversion, frame->data, frame->linesize, 0, height, avinfo->visual_aligned_buffer,
                     avinfo->visual_aligned_linesize);
  if (status < 1) {
    *err_msg = "The result of sws_scale is " + std::to_string(status);
    return -1;
  }

  int linesize = avinfo->visual_aligned_linesize[0];
  // Use the aligned buffer to create Tensor.
  if (linesize == width * channels) {
    Tensor::CreateFromMemory(TensorShape({height, width, channels}), (const DataType)DataType::DE_UINT8,
                             (const uchar *)avinfo->visual_aligned_buffer[0], output);
    return status;
  }

  // Use the unaligned buffer to create Tensor.
  // Ignore the unused padding bytes for each line.
  int i;
  uint8_t *src_address = avinfo->visual_aligned_buffer[0];
  uint8_t *target_address = avinfo->visual_unaligned_buffer;
  int src_offset = linesize;
  int target_offset = width * channels;
  for (i = 0; i < height; i++) {
    memcpy(target_address, src_address, target_offset);
    src_address += src_offset;
    target_address += target_offset;
  }
  Tensor::CreateFromMemory(TensorShape({height, width, channels}), (const DataType)DataType::DE_UINT8,
                           (const uchar *)avinfo->visual_unaligned_buffer, output);
  return status;
}

int AVDecodeAudioFrameInt16Packet(struct AudioVisual *avinfo, std::string *err_msg) {
  int status = 0;
  AVFrame *frame = avinfo->audio.frame;

  int channels = frame->channels;
  int64_t nb_samples = frame->nb_samples;
  int out_buffer_size = nb_samples * sizeof(int16_t);

  const uint8_t **out_data = (const uint8_t **)(frame->extended_data);

  if (avinfo->audio_int16_vector.size() <= 0) {
    avinfo->audio_int16_vector.resize(avinfo->audio.channels, std::vector<int16_t>());
  }

  int16_t audio_value = 0;
  for (int channel = 0; channel < channels; channel++) {
    for (int i = channel * sizeof(int16_t); i < out_buffer_size + channel * sizeof(int16_t); i += sizeof(int16_t)) {
      memcpy_s(&audio_value, sizeof(int16_t), out_data[0] + i, sizeof(int16_t));
      avinfo->audio_int16_vector[channel].push_back(audio_value);
    }
  }
  return status;
}

int AVDecodeAudioFrameInt16Planar(struct AudioVisual *avinfo, std::string *err_msg) {
  int status = 0;
  AVFrame *frame = avinfo->audio.frame;

  int channels = frame->channels;
  int64_t nb_samples = frame->nb_samples;

  const uint8_t **out_data = (const uint8_t **)(frame->extended_data);

  if (avinfo->audio_int16_vector.size() <= 0) {
    avinfo->audio_int16_vector.resize(avinfo->audio.channels, std::vector<int16_t>());
  }

  for (int channel = 0; channel < channels; channel++) {
    const int16_t *int16_data = reinterpret_cast<const int16_t *>(out_data[channel]);
    avinfo->audio_int16_vector[channel].insert(avinfo->audio_int16_vector[channel].end(), int16_data,
                                               int16_data + nb_samples);
  }
  return status;
}

int AVDecodeAudioFrameFloatPacket(struct AudioVisual *avinfo, std::string *err_msg) {
  int status = 0;
  AVFrame *frame = avinfo->audio.frame;

  int channels = frame->channels;
  int64_t nb_samples = frame->nb_samples;
  int out_buffer_size = nb_samples * sizeof(float);

  const uint8_t **out_data = (const uint8_t **)(frame->extended_data);

  if (avinfo->audio_float_vector.size() <= 0) {
    avinfo->audio_float_vector.resize(avinfo->audio.channels, std::vector<float>());
  }

  float audio_value = 0.0;
  for (int channel = 0; channel < channels; channel++) {
    for (int i = channel * sizeof(float); i < out_buffer_size + channel * sizeof(float); i += sizeof(float)) {
      memcpy_s(&audio_value, sizeof(float), out_data[0] + i, sizeof(float));
      avinfo->audio_float_vector[channel].push_back(audio_value);
    }
  }
  return status;
}

int AVDecodeAudioFrameFloatPlanar(struct AudioVisual *avinfo, std::string *err_msg) {
  int status = 0;
  AVFrame *frame = avinfo->audio.frame;

  int channels = frame->channels;
  int64_t nb_samples = frame->nb_samples;

  const uint8_t **out_data = (const uint8_t **)(frame->extended_data);

  if (avinfo->audio_float_vector.size() <= 0) {
    avinfo->audio_float_vector.resize(avinfo->audio.channels, std::vector<float>());
  }

  for (int channel = 0; channel < channels; channel++) {
    const float *float_data = reinterpret_cast<const float *>(out_data[channel]);
    avinfo->audio_float_vector[channel].insert(avinfo->audio_float_vector[channel].end(), float_data,
                                               float_data + nb_samples);
  }
  return status;
}

SwrContext *AVAllocateAudioConversion(struct AudioVisual *avinfo, AVSampleFormat out_sample_format,
                                      std::string *err_msg) {
  if (avinfo->audio_conversion != nullptr) {
    *err_msg = "audio_conversion should be freed firstly.";
    return nullptr;
  }

  AVFrame *frame = avinfo->audio.frame;
  int sample_rate = frame->sample_rate;
  int64_t channel_layout = frame->channel_layout;

  AVSampleFormat in_sample_format = (AVSampleFormat)(frame->format);

  SwrContext *swr_context = swr_alloc();
  if (swr_context == nullptr) {
    *err_msg = "Failed to get audio convert context.";
    return swr_context;
  }

  av_opt_set_int(swr_context, "in_channel_layout", channel_layout, 0);
  av_opt_set_int(swr_context, "out_channel_layout", channel_layout, 0);
  av_opt_set_int(swr_context, "in_sample_rate", sample_rate, 0);
  av_opt_set_int(swr_context, "out_sample_rate", sample_rate, 0);
  av_opt_set_sample_fmt(swr_context, "in_sample_fmt", in_sample_format, 0);
  av_opt_set_sample_fmt(swr_context, "out_sample_fmt", out_sample_format, 0);

  int result = swr_init(swr_context);
  if (result < 0) {
    *err_msg = "Failed to initialize the resampling context.";
    return swr_context;
  }

  avinfo->audio_conversion = swr_context;
  return swr_context;
}

int AVDecodeAudioFrameByConversion(struct AudioVisual *avinfo, std::string *err_msg) {
  int status = 0;
  AVFrame *frame = avinfo->audio.frame;

  if (avinfo->audio_float_vector.size() <= 0) {
    avinfo->audio_float_vector.resize(avinfo->audio.channels, std::vector<float>());
  }

  struct SwrContext *swr_context = avinfo->audio_conversion;
  AVSampleFormat out_sample_format = AV_SAMPLE_FMT_FLTP;
  if (swr_context == nullptr) {
    swr_context = AVAllocateAudioConversion(avinfo, out_sample_format, err_msg);
  }
  if (*err_msg != "" || swr_context == nullptr) {
    return -1;
  }

  int64_t nb_samples = frame->nb_samples;
  int sample_rate = frame->sample_rate;
  int64_t out_nb_samples = av_rescale_rnd(nb_samples, sample_rate, sample_rate, AV_ROUND_UP);

  uint8_t **out_data = nullptr;
  int linesize[2] = {0, 0};
  int channels = frame->channels;
  status = av_samples_alloc_array_and_samples(&out_data, linesize, channels, out_nb_samples, out_sample_format, 0);
  if (status < 0) {
    *err_msg = "Failed to call av_samples_alloc_array_and_samples.";
    return -1;
  }

  status = swr_convert(swr_context, out_data, out_nb_samples, (const uint8_t **)(frame->extended_data), nb_samples);
  if (status < 0) {
    *err_msg = "Failed to call swr_convert.";
    return -1;
  }

  for (int channel = 0; channel < channels; channel++) {
    float *float_data = reinterpret_cast<float *>(out_data[channel]);
    avinfo->audio_float_vector[channel].insert(avinfo->audio_float_vector[channel].end(), float_data,
                                               float_data + nb_samples);
  }

  if (out_data) {
    av_freep(out_data);
  }
  return status;
}

int AVDecodeAudioFrame(struct AudioVisual *avinfo, std::string *err_msg) {
  AVFrame *frame = avinfo->audio.frame;
  AVSampleFormat in_sample_format = (AVSampleFormat)(frame->format);

  if (avinfo->sample_format == AV_SAMPLE_FMT_NONE) {
    avinfo->sample_format = in_sample_format;
  } else {
    if (avinfo->sample_format != in_sample_format) {
      *err_msg = "Failed to support the change of sample format.";
      return -1;
    }
  }

  if (in_sample_format == AV_SAMPLE_FMT_S16) {
    return AVDecodeAudioFrameInt16Packet(avinfo, err_msg);
  }
  if (in_sample_format == AV_SAMPLE_FMT_S16P) {
    return AVDecodeAudioFrameInt16Planar(avinfo, err_msg);
  }

  if (in_sample_format == AV_SAMPLE_FMT_FLT) {
    return AVDecodeAudioFrameFloatPacket(avinfo, err_msg);
  }
  if (in_sample_format == AV_SAMPLE_FMT_FLTP) {
    return AVDecodeAudioFrameFloatPlanar(avinfo, err_msg);
  }

  return AVDecodeAudioFrameByConversion(avinfo, err_msg);
}

void AVAlignAudioFramesInt16(const std::vector<std::vector<int16_t>> &audio_vector, int audio_channels,
                             std::shared_ptr<Tensor> *audio_output, std::string *err_msg) {
  TensorShape shape({audio_channels, (int64_t)audio_vector[0].size()});
  if (Tensor::CreateEmpty(shape, DataType(DataType::DE_INT16), audio_output) != Status::OK()) {
    *err_msg = "Failed to call Tensor::CreateEmpty.";
    return;
  }
  for (int channel = 0; channel < audio_channels; channel++) {
    std::shared_ptr<Tensor> single_audio;
    if (Tensor::CreateFromVector(audio_vector[channel], &single_audio) != Status::OK()) {
      *err_msg = "Failed to call Tensor::CreateFromVector.";
      return;
    }
    (*audio_output)->InsertTensor({channel}, single_audio);
  }
}

void AVAlignAudioFramesFloat(const std::vector<std::vector<float>> &audio_vector, int audio_channels,
                             std::shared_ptr<Tensor> *audio_output, std::string *err_msg) {
  TensorShape shape({audio_channels, (int64_t)audio_vector[0].size()});
  if (Tensor::CreateEmpty(shape, DataType(DataType::DE_FLOAT32), audio_output) != Status::OK()) {
    *err_msg = "Failed to call Tensor::CreateEmpty.";
    return;
  }
  for (int channel = 0; channel < audio_channels; channel++) {
    std::shared_ptr<Tensor> single_audio;
    if (Tensor::CreateFromVector(audio_vector[channel], &single_audio) != Status::OK()) {
      *err_msg = "Failed to call Tensor::CreateFromVector.";
      return;
    }
    (*audio_output)->InsertTensor({channel}, single_audio);
  }
}

inline void GetVisualCurrentPts(struct AudioVisual *avinfo) {
  AVFrame *frame = avinfo->visual.frame;
  int64_t frame_number = avinfo->visual.frame_number;
  int timestamp_increment = avinfo->visual.timestamp_increment;

  // frame_number = 0 is the first frame
  // frame_number = 1 is the second frame
  // check whether the pts_number should be adjusted
  // for example
  // the frame_number       :  0, 1, 2, 3, 4, ...
  //  the frame->pkt_dts    :  2, 3, 4, 5, 6, ...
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

  int *adjust_pts_flag = &(avinfo->visual.adjust_pts_flag);
  if (frame_number == 1 && timestamp_increment == 1 && frame->pts == AV_NOPTS_VALUE &&
      frame->pkt_dts == frame->coded_picture_number && frame->pkt_dts - 1 == frame_number + 1) {
    *adjust_pts_flag = 1;
  }

  int64_t *current_pts = &(avinfo->visual.current_pts);
  *current_pts = frame->best_effort_timestamp;
  if (*current_pts == AV_NOPTS_VALUE) {
    *current_pts = frame_number * timestamp_increment;
  } else {
    if (timestamp_increment == 1) {
      if (frame_number == 0) {
        if (*current_pts > 1) {
          *current_pts = 1;
        }
      } else {
        if (*adjust_pts_flag) {
          *current_pts -= 1;
        }
      }
    }
  }
}

int AVDecodePacketVisual(struct AudioVisual *avinfo, AVPacket *packet, std::string *err_msg) {
  int status = 0;
  AVCodecContext *codec_context = avinfo->visual.codec_context;
  AVFrame *frame = avinfo->visual.frame;

  std::map<int64_t, std::shared_ptr<Tensor>> *output = &(avinfo->map_visual_tensor);
  int64_t *frame_number = &(avinfo->visual.frame_number);
  int64_t *current_pts = &(avinfo->visual.current_pts);
  int64_t start_pts = avinfo->visual.start_pts;
  int64_t end_pts = avinfo->visual.end_pts;
  int64_t *start_frame_number = &(avinfo->visual.start_frame_number);
  int64_t *end_frame_number = &(avinfo->visual.end_frame_number);

  status = avcodec_send_packet(codec_context, packet);
  if (status < 0) {
    *err_msg = "Failed to receive packet for visual frame " + std::to_string(*frame_number);
    if (packet == nullptr) {
      *err_msg += " when flushing the codec_context";
    }
    return status;
  }
  while (status >= 0) {
    std::shared_ptr<Tensor> frame_tensor;
    status = avcodec_receive_frame(codec_context, frame);
    if (status < 0) {
      if (status == AVERROR_EOF || status == AVERROR(EAGAIN)) {
        return 0;
      }
      *err_msg = "Failed to receive visual frame " + std::to_string(*frame_number) + ".";
      return status;
    }

    GetVisualCurrentPts(avinfo);

    if (*current_pts >= start_pts && *current_pts < end_pts) {
      status = AVDecodeVisualFrame(avinfo, &frame_tensor, err_msg);
    }

    av_frame_unref(frame);

    if (status < 0) {
      return status;
    }

    int64_t best_frame_number;

    if (frame->display_picture_number > 0) {
      best_frame_number = frame->display_picture_number;
    } else {
      best_frame_number = *frame_number;
    }
    if (*current_pts >= start_pts && *current_pts < end_pts) {
      if (start_pts > 0) {
        // Record the frame number corresponding to the start_pts
        if (*start_frame_number == 0) {
          *start_frame_number = best_frame_number;
        }
      }
      if (best_frame_number + 1 > *end_frame_number) {
        *end_frame_number = best_frame_number + 1;
      }
      output->insert(std::pair<int64_t, std::shared_ptr<Tensor>>(best_frame_number, frame_tensor));
    }

    if (best_frame_number + 1 > *frame_number) {
      *frame_number = best_frame_number + 1;
    }
  }

  return status;
}

int AVDecodePacketAudio(struct AudioVisual *avinfo, AVPacket *packet, std::string *err_msg) {
  int status = 0;
  AVCodecContext *codec_context = avinfo->audio.codec_context;
  AVFrame *frame = avinfo->audio.frame;

  int64_t *frame_number = &(avinfo->audio.frame_number);
  char err_buf[AV_ERROR_MAX_STRING_SIZE];

  status = avcodec_send_packet(codec_context, packet);
  if (status < 0) {
    *err_msg = "Failed to receive packet for audio frame " + std::to_string(*frame_number);
    if (packet == nullptr) {
      *err_msg += " when flushing the codec_context";
    }
    av_make_error_string(err_buf, AV_ERROR_MAX_STRING_SIZE, status);
    *err_msg += ". " + std::string(err_buf);
    return status;
  }
  while (status >= 0) {
    status = avcodec_receive_frame(codec_context, frame);
    if (status < 0) {
      if (status == AVERROR_EOF || status == AVERROR(EAGAIN)) {
        return 0;
      }
      *err_msg = "Failed to receive audio frame " + std::to_string(*frame_number) + ".";
      return status;
    }

    status = AVDecodeAudioFrame(avinfo, err_msg);

    *frame_number += 1;
    avinfo->nb_samples += frame->nb_samples;

    if (status < 0) {
      return status;
    }

    av_frame_unref(frame);
  }
  return status;
}

void AVOpenAudioStream(struct AudioVisual *avinfo, std::map<std::string, std::string> *metadata, std::string *err_msg) {
  int stream_index = AVFindAudioStream(avinfo);
  if (stream_index < 0) {
    return;
  }

  AVStream *stream = avinfo->audio.stream;
  avinfo->audio.codec_context = AVOpenStreamCodecContext(stream, err_msg);
  if (*err_msg != "") {
    return;
  }
  avinfo->sample_rate = avinfo->audio.codec_context->sample_rate;
  (*metadata)["audio_fps"] = std::to_string(avinfo->sample_rate);
  avinfo->audio.channels = avinfo->audio.codec_context->channels;

  // Calculate the time_base
  AVCalculateAudioTimeBase(avinfo, err_msg);
  if (*err_msg != "") {
    return;
  }

  AVCodecContext *codec_context = avinfo->audio.codec_context;
  (*metadata)["audio_bit_rate"] = std::to_string(codec_context->bit_rate);
  (*metadata)["audio_codec_id"] = std::to_string(codec_context->codec_id);
  (*metadata)["audio_codec_name"] = avcodec_get_name(codec_context->codec_id);
  (*metadata)["audio_frame_size"] = std::to_string(codec_context->frame_size);
  (*metadata)["audio_sample_fmt_id"] = std::to_string(codec_context->sample_fmt);
  (*metadata)["audio_sample_fmt_name"] = av_get_sample_fmt_name(codec_context->sample_fmt);
  (*metadata)["audio_time_base"] = std::to_string(avinfo->audio.time_base);
}

void AVOpenVisualStream(struct AudioVisual *avinfo, std::map<std::string, std::string> *metadata,
                        std::string *err_msg) {
  int stream_index = AVFindVisualStream(avinfo);
  if (stream_index < 0) {
    return;
  }

  AVStream *stream = avinfo->visual.stream;
  avinfo->visual.codec_context = AVOpenStreamCodecContext(stream, err_msg);
  if (*err_msg != "") {
    return;
  }
  // check the pixel format
  if (stream->codecpar->format == AV_PIX_FMT_NONE) {
    *err_msg = avinfo->filename + " is not supported.";
    *err_msg += "The pixel format is AV_PIX_FMT_NONE.";
    return;
  }

  avinfo->image_height = stream->codecpar->height;
  avinfo->image_width = stream->codecpar->width;

  AVCalculateVisualFrameRate(avinfo, err_msg);
  if (*err_msg != "") {
    return;
  }
  (*metadata)["video_fps"] = std::to_string(avinfo->visual.frame_rate);

  // Calculate the time_base
  AVCalculateVisualTimeBase(avinfo, err_msg);
  if (*err_msg != "") {
    return;
  }

  AVRational time_base = stream->time_base;
  AVRational avg_frame_rate = stream->avg_frame_rate;
  avinfo->visual.timestamp_increment = (time_base.den * avg_frame_rate.den) / (time_base.num * avg_frame_rate.num);

  AVCodecContext *codec_context = avinfo->visual.codec_context;
  (*metadata)["video_bit_rate"] = std::to_string(codec_context->bit_rate);
  (*metadata)["video_codec_id"] = std::to_string(codec_context->codec_id);
  (*metadata)["video_codec_name"] = avcodec_get_name(codec_context->codec_id);
  (*metadata)["video_gop_size"] = std::to_string(codec_context->gop_size);
  (*metadata)["video_max_b_frames"] = std::to_string(codec_context->max_b_frames);
  (*metadata)["video_mb_decision"] = std::to_string(codec_context->mb_decision);
  (*metadata)["video_pix_fmt_id"] = std::to_string(codec_context->pix_fmt);
  (*metadata)["video_pix_fmt_name"] = av_get_pix_fmt_name(codec_context->pix_fmt);
  (*metadata)["video_time_base"] = std::to_string(avinfo->visual.time_base);

  if (codec_context->codec_id == AV_CODEC_ID_MPEG2VIDEO && codec_context->max_b_frames == 0) {
    (*metadata)["video_max_b_frames"] = "2";
  }
  if (codec_context->codec_id == AV_CODEC_ID_MPEG1VIDEO && codec_context->mb_decision == 0) {
    (*metadata)["video_mb_decision"] = "2";
  }

  int width = avinfo->image_width;
  int height = avinfo->image_height;

  AVPixelFormat from_format = avinfo->visual.codec_context->pix_fmt;

  AVPixelFormat target_format = AV_PIX_FMT_RGB24;
  int channels = kDefaultImageChannel;
  avinfo->visual.channels = channels;

  int align = kMaxImageChannel * kMaxImageChannel;
  if (avinfo->visual_aligned_buffer[0] == nullptr) {
    // adjust the width, height according to the codec_context
    int adjusted_width = width;
    int adjusted_height = height;
    avcodec_align_dimensions(codec_context, &adjusted_width, &adjusted_height);

    // Some codecs need extra 16 bytes, then add 1 extra line.
    adjusted_height += 1;

    av_image_alloc(avinfo->visual_aligned_buffer, avinfo->visual_aligned_linesize, adjusted_width, adjusted_height,
                   target_format, align);
  }
  if (avinfo->visual_aligned_buffer[0] == nullptr) {
    *err_msg = "Failed to allocate visual_aligned_buffer.";
    return;
  }

  if (avinfo->visual_unaligned_buffer == nullptr) {
    avinfo->visual_unaligned_buffer = reinterpret_cast<uint8_t *>(calloc((height + 1) * width * channels, 1));
  }
  if (avinfo->visual_unaligned_buffer == nullptr) {
    *err_msg = "Failed to allocate visual_unaligned_buffer.";
    return;
  }

  SwsContext *conversion = sws_getContext(width, height, from_format, width, height, target_format,
                                          avinfo->visual.conversion_flags, nullptr, nullptr, nullptr);
  if (conversion == nullptr) {
    *err_msg = "Failed to get visual convert context.";
    return;
  }
  avinfo->visual_conversion = conversion;
}

void AVGenereateAudioInt16Tensor(const std::vector<std::vector<int16_t>> &audio_vector, int audio_channels,
                                 std::shared_ptr<Tensor> *audio_output, std::string *err_msg) {
  if (audio_vector.size() > 0) {
    AVAlignAudioFramesInt16(audio_vector, audio_channels, audio_output, err_msg);
  } else {
    TensorShape audio_shape = TensorShape({1, 0});
    if (Tensor::CreateEmpty(audio_shape, DataType(DataType::DE_INT16), audio_output) != Status::OK()) {
      *err_msg = "Failed to call Tensor::CreateEmpty.";
      return;
    }
  }
}

void AVGenereateAudioFloatTensor(const std::vector<std::vector<float>> &audio_vector, int audio_channels,
                                 std::shared_ptr<Tensor> *audio_output, std::string *err_msg) {
  if (audio_vector.size() > 0) {
    AVAlignAudioFramesFloat(audio_vector, audio_channels, audio_output, err_msg);
  } else {
    TensorShape audio_shape = TensorShape({1, 0});
    if (Tensor::CreateEmpty(audio_shape, DataType(DataType::DE_FLOAT32), audio_output) != Status::OK()) {
      *err_msg = "Failed to call Tensor::CreateEmpty.";
      return;
    }
  }
}

void AVGenereateVisualTensor(struct AudioVisual *avinfo, std::shared_ptr<Tensor> *visual_output, std::string *err_msg) {
  int tensor_size = static_cast<int32_t>(avinfo->map_visual_tensor.size());
  int image_height = avinfo->image_height;
  int image_width = avinfo->image_width;
  int64_t start_frame_number = avinfo->visual.start_frame_number;

  TensorShape shape({tensor_size, image_height, image_width, kDefaultImageRank});
  if (Tensor::CreateEmpty(shape, DataType(DataType::DE_UINT8), visual_output) != Status::OK()) {
    *err_msg = "Failed to call Tensor::CreateEmpty.";
    return;
  }
  for (auto &visual_frame : avinfo->map_visual_tensor) {
    (*visual_output)->InsertTensor({visual_frame.first - start_frame_number}, visual_frame.second);
  }
}

void AudioRemoveInt16Point(struct AudioVisual *avinfo) {
  int k;
  std::vector<int16_t>::iterator it_begin;

  int64_t start_pts = avinfo->audio.start_pts;
  int64_t end_pts = avinfo->audio.end_pts;
  int64_t point_number = avinfo->nb_samples;
  int channels = avinfo->audio.channels;

  for (k = 0; k < channels; k++) {
    it_begin = avinfo->audio_int16_vector[k].begin();

    avinfo->audio_int16_vector[k].erase(it_begin + end_pts, it_begin + point_number);
    avinfo->audio_int16_vector[k].erase(it_begin, it_begin + start_pts);
  }
}

void AudioRemoveFloatPoint(struct AudioVisual *avinfo) {
  int k;
  std::vector<float>::iterator it_begin;

  int64_t start_pts = avinfo->audio.start_pts;
  int64_t end_pts = avinfo->audio.end_pts;
  int64_t point_number = avinfo->nb_samples;
  int channels = avinfo->audio.channels;

  for (k = 0; k < channels; k++) {
    it_begin = avinfo->audio_float_vector[k].begin();

    avinfo->audio_float_vector[k].erase(it_begin + end_pts, it_begin + point_number);
    avinfo->audio_float_vector[k].erase(it_begin, it_begin + start_pts);
  }
}

void AudioStartEnd(struct AudioVisual *avinfo, std::string *err_msg) {
  if (avinfo->audio.stream_index < 0 || avinfo->visual.stream_index < 0) {
    return;
  }

  int64_t start_frame_number = avinfo->visual.start_frame_number;
  int64_t end_frame_number = avinfo->visual.end_frame_number;
  int64_t frame_number = avinfo->visual.frame_number;

  int64_t point_number = avinfo->nb_samples;
  if (point_number < 1 || frame_number < 1) {
    return;
  }

  int64_t start_point = (point_number * start_frame_number) / frame_number;
  if (start_point * frame_number != point_number * start_frame_number) {
    // round up
    start_point += 1;
  }
  int64_t end_point = (point_number * end_frame_number) / frame_number;

  avinfo->audio.start_pts = start_point;
  avinfo->audio.end_pts = end_point;

  if (start_point < 1 && end_point >= point_number) {
    return;
  }

  if (avinfo->sample_format == AV_SAMPLE_FMT_S16 || avinfo->sample_format == AV_SAMPLE_FMT_S16P) {
    AudioRemoveInt16Point(avinfo);
  } else {
    AudioRemoveFloatPoint(avinfo);
  }
}

void AVReadPackets(struct AudioVisual *avinfo, std::shared_ptr<Tensor> *visual_output,
                   std::shared_ptr<Tensor> *audio_output, std::string *err_msg) {
  int audio_decode_status = 0;
  int video_decode_status = 0;

  AVFormatContext *avformat = avinfo->avformat;
  AVPacket *packet = avinfo->packet;

  while (av_read_frame(avformat, packet) >= 0) {
    if (packet->stream_index == avinfo->audio.stream_index && audio_decode_status >= 0) {
      audio_decode_status = AVDecodePacketAudio(avinfo, packet, err_msg);
      // Print and ignotr the error message during reading audio
      if (audio_decode_status < 0) {
        MS_LOG(WARNING) << avinfo->filename + ". " + *err_msg;
        *err_msg = "";
      }
    }

    if (packet->stream_index == avinfo->visual.stream_index && video_decode_status >= 0) {
      video_decode_status = AVDecodePacketVisual(avinfo, packet, err_msg);
    }
    av_packet_unref(packet);

    if (video_decode_status < 0) {
      return;
    }
  }

  if (audio_decode_status >= 0 && avinfo->audio.stream_index >= 0) {
    // Flush the audio codec with a null packet
    AVDecodePacketAudio(avinfo, nullptr, err_msg);
  }

  if (video_decode_status >= 0 && avinfo->visual.stream_index >= 0) {
    // Flush the visual codec with a null packet
    AVDecodePacketVisual(avinfo, nullptr, err_msg);
  }
  if (*err_msg != "") {
    return;
  }

  AVGenereateVisualTensor(avinfo, visual_output, err_msg);
  if (*err_msg != "") {
    return;
  }

  AudioStartEnd(avinfo, err_msg);
  if (*err_msg != "") {
    return;
  }

  if (avinfo->sample_format == AV_SAMPLE_FMT_S16 || avinfo->sample_format == AV_SAMPLE_FMT_S16P) {
    AVGenereateAudioInt16Tensor(avinfo->audio_int16_vector, avinfo->audio.channels, audio_output, err_msg);
  } else {
    AVGenereateAudioFloatTensor(avinfo->audio_float_vector, avinfo->audio.channels, audio_output, err_msg);
  }
}

void VisualStartEnd(struct AudioVisual *avinfo, float start_pts, float end_pts, const std::string &pts_unit,
                    std::string *err_msg) {
  if (avinfo->visual.stream_index >= 0) {
    if (pts_unit == "pts") {
      avinfo->visual.start_pts = static_cast<int64_t>(start_pts);
      avinfo->visual.end_pts = static_cast<int64_t>(end_pts);
    } else {
      avinfo->visual.start_pts = static_cast<int64_t>(start_pts / avinfo->visual.time_base);
      avinfo->visual.end_pts = static_cast<int64_t>(end_pts / avinfo->visual.time_base);
    }
  }
}

void AVGenerateDefaultOutput(std::shared_ptr<Tensor> *video_output, std::shared_ptr<Tensor> *audio_output) {
  TensorShape video_shape({0, 1, 1, kDefaultImageRank});
  Tensor::CreateEmpty(video_shape, DataType(DataType::DE_UINT8), video_output);
  TensorShape audio_shape({1, 0});
  Tensor::CreateEmpty(audio_shape, DataType(DataType::DE_FLOAT32), audio_output);
}

Status ReadVideo(const std::string &filename, std::shared_ptr<Tensor> *video_output,
                 std::shared_ptr<Tensor> *audio_output, std::map<std::string, std::string> *metadata_output,
                 float start_pts, float end_pts, const std::string &pts_unit) {
  // Check the output parameters
  RETURN_UNEXPECTED_IF_NULL(video_output);
  RETURN_UNEXPECTED_IF_NULL(audio_output);
  RETURN_UNEXPECTED_IF_NULL(metadata_output);

  // Check the input parameter: start_pts
  if (start_pts < 0) {
    RETURN_STATUS_UNEXPECTED("ReadVideo: Not supported start_pts for " + std::to_string(start_pts) + " .");
  }
  // Check the input parameter: end_pts
  if (end_pts <= start_pts) {
    RETURN_STATUS_UNEXPECTED("ReadVideo: Not supported end_pts for " + std::to_string(end_pts) + " .");
  }
  // Check the input parameter: pts_unit
  if (pts_unit != "pts" && pts_unit != "sec") {
    RETURN_STATUS_UNEXPECTED("ReadVideo: Not supported pts_unit for " + pts_unit + " .");
  }

  std::string err_msg = "";
  struct AudioVisual avinfo;

  av_log_set_level(avinfo.av_log_level);

  // check the input parameter filename and open it
  AVOpenFile(filename, &avinfo, &err_msg);
  if (err_msg != "") {
    if (err_msg.find("has invalid file size") != err_msg.npos) {
      AVGenerateDefaultOutput(video_output, audio_output);
      MS_LOG(WARNING) << err_msg;
      return Status::OK();
    }

    AVReleaseResources(&avinfo);
    RETURN_STATUS_UNEXPECTED("ReadVideo: " + err_msg);
  }

  // Allocate the packet
  AVPacketAllocate(&avinfo, &err_msg);
  if (err_msg != "") {
    AVReleaseResources(&avinfo);
    RETURN_STATUS_UNEXPECTED("ReadVideo: " + err_msg);
  }

  // Allocate the frames
  AVFrameAllocate(&avinfo, &(avinfo.audio), &err_msg);
  if (err_msg != "") {
    AVReleaseResources(&avinfo);
    RETURN_STATUS_UNEXPECTED("ReadVideo: " + err_msg);
  }
  AVFrameAllocate(&avinfo, &(avinfo.visual), &err_msg);
  if (err_msg != "") {
    AVReleaseResources(&avinfo);
    RETURN_STATUS_UNEXPECTED("ReadVideo: " + err_msg);
  }

  // Open the video stream and decoder
  AVOpenVisualStream(&avinfo, metadata_output, &err_msg);
  if (err_msg != "") {
    AVReleaseResources(&avinfo);
    RETURN_STATUS_UNEXPECTED("ReadVideo: " + err_msg);
  }

  // Open the audio stream and decoder
  AVOpenAudioStream(&avinfo, metadata_output, &err_msg);
  if (err_msg != "") {
    AVReleaseResources(&avinfo);
    RETURN_STATUS_UNEXPECTED("ReadVideo: " + err_msg);
  }

  if (avinfo.visual.stream_index < 0 && avinfo.audio.stream_index < 0) {
    AVReleaseResources(&avinfo);
    RETURN_STATUS_UNEXPECTED("ReadVideo: Neither audio nor visual is found.");
  }

  VisualStartEnd(&avinfo, start_pts, end_pts, pts_unit, &err_msg);
  if (err_msg != "") {
    AVReleaseResources(&avinfo);
    RETURN_STATUS_UNEXPECTED("ReadVideo: " + err_msg);
  }

  // Read the packets
  AVReadPackets(&avinfo, video_output, audio_output, &err_msg);
  if (err_msg != "") {
    AVReleaseResources(&avinfo);
    RETURN_STATUS_UNEXPECTED("ReadVideo: " + err_msg);
  }
  AVReleaseResources(&avinfo);
  return Status::OK();
}
#else
Status ReadVideo(const std::string &filename, std::shared_ptr<Tensor> *visual_output,
                 std::shared_ptr<Tensor> *audio_output, std::map<std::string, std::string> *metadata_output,
                 float start_pts, float end_pts, const std::string &pts_unit) {
  std::string err_msg = "ReadVideo is not supported.";
  return Status(StatusCode::kMDNotImplementedYet, err_msg);
}
#endif
}  // namespace dataset
}  // namespace mindspore
