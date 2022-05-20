/**
 * ============================================================================
 *
 * Copyright (C) 2018, Hisilicon Technologies Co., Ltd. All Rights Reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 *   1 Redistributions of source code must retain the above copyright notice,
 *     this list of conditions and the following disclaimer.
 *
 *   2 Redistributions in binary form must reproduce the above copyright notice,
 *     this list of conditions and the following disclaimer in the documentation
 *     and/or other materials provided with the distribution.
 *
 *   3 Neither the names of the copyright holders nor the names of the
 *   contributors may be used to endorse or promote products derived from this
 *   software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 * ============================================================================
 */

#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_KERNELS_IMAGE_DVPP_DVPP_VIDEO_H
#define MINDSPORE_CCSRC_MINDDATA_DATASET_KERNELS_IMAGE_DVPP_DVPP_VIDEO_H

#include <dirent.h>
#include <stdint.h>
#include <unistd.h>
#include <iostream>
#include <string>
#include <memory>
#include <vector>
#include <thread>
#include "utils/ThreadSafeQueue.h"
#include "utils/VdecHelper.h"

#define INVALID_CHANNEL_ID -1
#define INVALID_STREAM_FORMAT -1
#define VIDEO_CHANNEL_MAX 23

typedef int (*FrameProcessCallBack)(void *callback_param, void *frame_data, int frame_size);

enum DecodeStatus {
  DECODE_ERROR = -1,
  DECODE_UNINIT = 0,
  DECODE_READY = 1,
  DECODE_START = 2,
  DECODE_FRAME_EXTRACT_FINISHED = 3,
  DECODE_DVPP_FINISHED = 4,
  DECODE_FINISHED = 5
};

const uint32_t DVPP_VIDEO_H264 = 0;
const uint32_t DVPP_VIDEO_H265 = 1;

class ChannelIdGenerator {
 public:
  ChannelIdGenerator() {
    for (int i = 0; i < VIDEO_CHANNEL_MAX; i++) {
      channelId_[i] = INVALID_CHANNEL_ID;
    }
  }
  ~ChannelIdGenerator(){};

  int GenerateChannelId(void) {
    std::lock_guard<std::mutex> lock(mutex_lock_);
    for (int i = 0; i < VIDEO_CHANNEL_MAX; i++) {
      if (channelId_[i] == INVALID_CHANNEL_ID) {
        channelId_[i] = i;
        return i;
      }
    }

    return INVALID_CHANNEL_ID;
  }

  void ReleaseChannelId(int channelId) {
    std::lock_guard<std::mutex> lock(mutex_lock_);
    if ((channelId >= 0) && (channelId < VIDEO_CHANNEL_MAX)) {
      channelId_[channelId] = INVALID_CHANNEL_ID;
    }
  }

 private:
  int channelId_[VIDEO_CHANNEL_MAX];
  mutable std::mutex mutex_lock_;
};

class FrameExtarct {
 public:
  FrameExtarct(uint8_t *data, uint32_t size, uint32_t width, uint32_t height, uint32_t type);
  ~FrameExtarct() {}
  void Decode(FrameProcessCallBack callback, void *callbackParam);
  int IsFinished() { return isFinished_; };
  void StopDecode() { isStop_ = true; }

 private:
  uint8_t *data_;
  uint32_t size_;

  uint32_t frameWidth_;
  uint32_t frameHeight_;
  int videoType_;

  bool isFinished_;
  bool isStop_;
};

class DvppVideo {
 public:
  /**
   * @brief DvppVideo constructor
   */
  DvppVideo(aclrtContext context, uint8_t *data, uint32_t size, uint32_t width, uint32_t height, uint32_t type,
            uint32_t out_format, std::string output);

  /**
   * @brief DvppVideo destructor
   */
  ~DvppVideo();

  static void FrameDecodeThreadFunction(void *decoderSelf);
  static AclLiteError FrameDecodeCallback(void *context, void *frameData, int frameSize);
  static void DvppVdecCallback(acldvppStreamDesc *input, acldvppPicDesc *output, void *userdata);

  void ProcessDecodedImage(std::shared_ptr<ImageData> frameData);
  void DecodeH26xFrame() { frameExtarct_->Decode(&DvppVideo::FrameDecodeCallback, (void *)this); }

  AclLiteError Init();
  void SetStatus(DecodeStatus status) { status_ = status; }
  DecodeStatus GetStatus() { return status_; }

  AclLiteError Read(ImageData &image);

  AclLiteError DumpFrame();

  AclLiteError SetAclContext();
  AclLiteError Close();

  void DestroyResource();
  bool IsStop() { return isStop_; }
  bool IsJam() { return isJam_; }

 private:
  AclLiteError InitResource();
  AclLiteError InitVdecDecoder();
  AclLiteError InitFrameExtractor();
  void StartFrameDecoder();
  AclLiteError FrameImageEnQueue(std::shared_ptr<ImageData> frameData);
  std::shared_ptr<ImageData> FrameImageOutQueue(bool noWait = false);

  void SaveYuvFile(FILE *const fd, const ImageData &frame);

 private:
  uint8_t *data_;
  uint32_t size_;

  uint32_t frameWidth_;
  uint32_t frameHeight_;

  /* 1：YUV420 semi-planner（nv12）
     2：YVU420 semi-planner（nv21）
  */
  uint32_t format_;
  std::string output_;

  bool isStop_;
  bool isReleased_;
  bool isJam_;
  DecodeStatus status_;
  aclrtContext context_;
  aclrtRunMode runMode_;
  int channelId_;
  int streamFormat_;
  uint32_t frameId_;
  uint32_t finFrameCnt_;
  int64_t lastDecodeTime_;
  std::thread decodeThread_;
  FrameExtarct *frameExtarct_;
  VdecHelper *dvppVdec_;
  ThreadSafeQueue<std::shared_ptr<ImageData>> frameImageQueue_;
};

#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_KERNELS_IMAGE_DVPP_DVPP_VIDEO_H
