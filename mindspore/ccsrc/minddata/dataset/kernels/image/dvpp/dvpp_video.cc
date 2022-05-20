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
#include <cstring>
#include <fstream>
#include <iostream>
#include <malloc.h>
#include <memory>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/time.h>
#include <thread>
#include <unistd.h>

#include "dvpp_video.h"
#include "mindspore/core/utils/log_adapter.h"
#include "utils/AclLiteUtils.h"

using namespace std;

namespace {
const int64_t kUsec = 1000000;
const uint32_t kDecodeFrameQueueSize = 256;
const int kDecodeQueueOpWait = 10000;      //  decode wait 10ms/frame
const int kFrameEnQueueRetryTimes = 1000;  //  max wait time for the frame to enter in queue
const int kQueueOpRetryTimes = 1000;
const int kOutputJamWait = 10000;
const int kInvalidTpye = -1;
const int kWaitDecodeFinishInterval = 1000;

ChannelIdGenerator channelIdGenerator;

}  // namespace

FrameExtarct::FrameExtarct(uint8_t *data, uint32_t size, uint32_t width, uint32_t height, uint32_t type)
    : data_(data), size_(size), frameWidth_(width), frameHeight_(height) {
  isFinished_ = false;
  isStop_ = false;
  videoType_ = (type == 0) ? DVPP_VIDEO_H265 : DVPP_VIDEO_H264;
}

void FrameExtarct::Decode(FrameProcessCallBack callback, void *callbackParam) {
  MS_LOG(INFO) << "Start extarct frame from video...";

  int32_t i = 0;
  int32_t usedBytes = 0;
  int32_t readLen = 0;
  uint32_t count = 0;
  uint8_t *bufPointer = NULL;
  bool isFindStart = false;
  bool isFindEnd = false;
  bool processOk = true;

  while (!isStop_ && processOk) {
    isFindStart = false;
    isFindEnd = false;

    bufPointer = data_ + usedBytes;
    readLen = size_ - usedBytes;
    if (readLen <= 0) {
      break;
    }

    if (videoType_ == DVPP_VIDEO_H264) {  // H264
      for (i = 0; i < readLen - 8; i++) {
        int32_t tmp = bufPointer[i + 3] & 0x1F;
        // Find 00 00 01
        if ((bufPointer[i] == 0) && (bufPointer[i + 1] == 0) && (bufPointer[i + 2] == 1) &&
            (((tmp == 0x5 || tmp == 0x1) && ((bufPointer[i + 4] & 0x80) == 0x80)) ||
             (tmp == 20 && (bufPointer[i + 7] & 0x80) == 0x80))) {
          isFindStart = true;
          i += 8;
          break;
        }
      }

      for (; i < readLen - 8; i++) {
        int32_t tmp = bufPointer[i + 3] & 0x1F;
        // Find 00 00 01
        if ((bufPointer[i] == 0) && (bufPointer[i + 1] == 0) && (bufPointer[i + 2] == 1) &&
            ((tmp == 15) || (tmp == 7) || (tmp == 8) || (tmp == 6) ||
             ((tmp == 5 || tmp == 1) && ((bufPointer[i + 4] & 0x80) == 0x80)) ||
             (tmp == 20 && (bufPointer[i + 7] & 0x80) == 0x80))) {
          isFindEnd = true;
          break;
        }
      }

      if (i > 0) {
        readLen = i;
      }

      if (isFindStart == false) {
        MS_LOG(ERROR) << "Channel can not find H264 start code: readLen " << readLen << ", usedBytes " << usedBytes
                      << ".!";
      }
      if (isFindEnd == false) {
        readLen = i + 8;
      }
    } else if (videoType_ == DVPP_VIDEO_H265) {  // H265
      bool isNewPic = false;

      for (i = 0; i < readLen - 6; i++) {
        uint32_t tmp = (bufPointer[i + 3] & 0x7E) >> 1;
        // Find 00 00 01
        if ((bufPointer[i + 0] == 0) && (bufPointer[i + 1] == 0) && (bufPointer[i + 2] == 1) &&
            (tmp >= 0 && tmp <= 21) && ((bufPointer[i + 5] & 0x80) == 0x80)) {
          isNewPic = true;
        }

        if (isNewPic == true) {
          isFindStart = true;
          i += 6;
          break;
        }
      }

      for (; i < readLen - 6; i++) {
        uint32_t tmp = (bufPointer[i + 3] & 0x7E) >> 1;
        // Find 00 00 01
        isNewPic = ((bufPointer[i + 0] == 0) && (bufPointer[i + 1] == 0) && (bufPointer[i + 2] == 1) &&
                    ((tmp == 32) || (tmp == 33) || (tmp == 34) || (tmp == 39) || (tmp == 40) ||
                     ((tmp >= 0 && tmp <= 21) && (bufPointer[i + 5] & 0x80) == 0x80)));

        if (isNewPic == true) {
          isFindEnd = true;
          break;
        }
      }
      if (i > 0) {
        readLen = i;
      }

      if (isFindStart == false) {
        MS_LOG(ERROR) << "Channel can not find H265 start code: readLen " << readLen << ", usedBytes " << usedBytes
                      << ".!";
      }

      if (isFindEnd == false) {
        readLen = i + 6;
      }
    }
    int ret = callback(callbackParam, bufPointer, readLen);
    if (ret != 0) {
      processOk = false;
      break;
    }
    count++;
    usedBytes = usedBytes + readLen;
  }
  // Frame count

  isFinished_ = true;
  MS_LOG(INFO) << "FrameExtarct decoder finished, frame count: " << count << ".";
}

DvppVideo::DvppVideo(aclrtContext context, uint8_t *data, uint32_t size, uint32_t width, uint32_t height, uint32_t type,
                     uint32_t out_format, const std::string output)
    : data_(data),
      size_(size),
      frameWidth_(width),
      frameHeight_(height),
      format_(out_format),
      output_(output),
      isStop_(false),
      isReleased_(false),
      isJam_(false),
      status_(DECODE_UNINIT),
      context_(context),
      channelId_(INVALID_CHANNEL_ID),
      streamFormat_(type),
      frameId_(0),
      finFrameCnt_(0),
      lastDecodeTime_(0),
      frameExtarct_(nullptr),
      dvppVdec_(nullptr),
      frameImageQueue_(kDecodeFrameQueueSize) {}

DvppVideo::~DvppVideo() { DestroyResource(); }

void DvppVideo::DestroyResource() {
  if (isReleased_) return;
  // 1. stop ffmpeg
  isStop_ = true;
  frameExtarct_->StopDecode();
  while ((status_ >= DECODE_START) && (status_ < DECODE_FRAME_EXTRACT_FINISHED)) {
    usleep(kWaitDecodeFinishInterval);
  }
  // 2. delete ffmpeg decoder
  delete frameExtarct_;
  frameExtarct_ = nullptr;

  // 3. release dvpp vdec
  //  delete dvppVdec_;
  dvppVdec_->DestroyResource();
  // dvppVdec_ = nullptr;

  // 4. release image memory in decode output queue
  do {
    shared_ptr<ImageData> frame = FrameImageOutQueue(true);
    if (frame == nullptr) {
      break;
    }

    if (frame->data != nullptr) {
      acldvppFree(frame->data.get());
      frame->data = nullptr;
    }
  } while (1);
  // 5. release channel id
  channelIdGenerator.ReleaseChannelId(channelId_);

  isReleased_ = true;
}

AclLiteError DvppVideo::InitResource() {
  aclError aclRet;
  // use current thread context default
  if (context_ == nullptr) {
    aclRet = aclrtGetCurrentContext(&context_);
    if ((aclRet != ACL_SUCCESS) || (context_ == nullptr)) {
      MS_LOG(ERROR) << "Get current acl context error: " << aclRet;
      return ACLLITE_ERROR_GET_ACL_CONTEXT;
    }
  }
  // Get current run mode
  aclRet = aclrtGetRunMode(&runMode_);
  if (aclRet != ACL_SUCCESS) {
    MS_LOG(ERROR) << "acl get run mode failed";
    return ACLLITE_ERROR_GET_RUM_MODE;
  }

  return ACLLITE_OK;
}

AclLiteError DvppVideo::InitVdecDecoder() {
  // Generate a unique channel id for video decoder
  channelId_ = channelIdGenerator.GenerateChannelId();
  if (channelId_ == INVALID_CHANNEL_ID) {
    MS_LOG(ERROR) << "Decoder number excessive " << VIDEO_CHANNEL_MAX;
    return ACLLITE_ERROR_TOO_MANY_VIDEO_DECODERS;
  }

  // Create dvpp vdec to decode h26x data
  dvppVdec_ = new VdecHelper(channelId_, frameWidth_, frameHeight_, streamFormat_, DvppVideo::DvppVdecCallback);

  AclLiteError ret = dvppVdec_->SetFormat(format_);
  if (ret != ACLLITE_OK) {
    MS_LOG(ERROR) << "Dvpp vdec set out format failed";
  }
  ret = dvppVdec_->Init();
  if (ret != ACLLITE_OK) {
    MS_LOG(ERROR) << "Dvpp vdec init failed";
  }

  ret = this->dvppVdec_->VideoParamCheck();
  if (ret != ACLLITE_OK) {
    this->SetStatus(DECODE_ERROR);
    MS_LOG(ERROR) << "Dvpp vdec check param failed " << ret;
    return ret;
  }

  return ret;
}

AclLiteError DvppVideo::InitFrameExtractor() {
  // Create ffmpeg decoder to parse video stream to h26x frame data
  frameExtarct_ = new FrameExtarct(data_, size_, frameWidth_, frameHeight_, streamFormat_);
  return ACLLITE_OK;
}

AclLiteError DvppVideo::Init() {
  // Open video stream, if open failed before, return error directly
  if (status_ == DECODE_ERROR) return ACLLITE_ERROR_OPEN_VIDEO_UNREADY;
  // If open ok already
  if (status_ != DECODE_UNINIT) return ACLLITE_OK;
  // Init acl resource
  AclLiteError ret = InitResource();
  if (ret != ACLLITE_OK) {
    this->SetStatus(DECODE_ERROR);
    MS_LOG(ERROR) << "Dvpp video init resource failed " << ret;
    return ret;
  }
  // Init ffmpeg decoder
  ret = InitFrameExtractor();
  if (ret != ACLLITE_OK) {
    this->SetStatus(DECODE_ERROR);
    MS_LOG(ERROR) << "Dvpp video init FrameExtractor failed " << ret;
    return ret;
  }
  // Init dvpp vdec decoder
  ret = InitVdecDecoder();
  if (ret != ACLLITE_OK) {
    this->SetStatus(DECODE_ERROR);
    MS_LOG(ERROR) << "Dvpp video init Vdec failed " << ret;
    return ret;
  }
  // Set init ok
  this->SetStatus(DECODE_READY);
  MS_LOG(INFO) << "Dvpp video init ok";

  return ACLLITE_OK;
}

// dvpp vdec callback
void DvppVideo::DvppVdecCallback(acldvppStreamDesc *input, acldvppPicDesc *output, void *userData) {
  DvppVideo *decoder = (DvppVideo *)userData;
  // Get decoded image parameters
  shared_ptr<ImageData> image = make_shared<ImageData>();
  image->format = acldvppGetPicDescFormat(output);
  image->width = acldvppGetPicDescWidth(output);
  image->height = acldvppGetPicDescHeight(output);
  image->alignWidth = acldvppGetPicDescWidthStride(output);
  image->alignHeight = acldvppGetPicDescHeightStride(output);
  image->size = acldvppGetPicDescSize(output);

  void *vdecOutBufferDev = acldvppGetPicDescData(output);
  image->data = SHARED_PTR_DVPP_BUF(vdecOutBufferDev);

  // Put the decoded image to queue for read
  decoder->ProcessDecodedImage(image);
  // Release resouce
  aclError ret = acldvppDestroyPicDesc(output);
  if (ret != ACL_SUCCESS) {
    MS_LOG(ERROR) << "Dvpp vdec destory pic desc failed " << ret;
  }

  if (input != nullptr) {
    void *inputBuf = acldvppGetStreamDescData(input);
    if (inputBuf != nullptr) {
      acldvppFree(inputBuf);
    }

    aclError ret = acldvppDestroyStreamDesc(input);
    if (ret != ACL_SUCCESS) {
      MS_LOG(ERROR) << "Dvpp vdec destory input stream failed " << ret;
    }
  }
}

void DvppVideo::ProcessDecodedImage(shared_ptr<ImageData> frameData) {
  finFrameCnt_++;
  if (YUV420SP_SIZE(frameData->width, frameData->height) != frameData->size) {
    MS_LOG(ERROR) << "Invalid decoded frame parameter, width " << frameData->width << ", height " << frameData->height
                  << ", size " << frameData->size << ", buffer " << static_cast<void *>(frameData->data.get());
    return;
  }

  FrameImageEnQueue(frameData);

  if ((status_ == DECODE_FRAME_EXTRACT_FINISHED) && (finFrameCnt_ >= frameId_)) {
    MS_LOG(INFO) << "Last frame decoded by dvpp, change status to " << DECODE_DVPP_FINISHED;
    this->SetStatus(DECODE_DVPP_FINISHED);
  }
}

AclLiteError DvppVideo::FrameImageEnQueue(shared_ptr<ImageData> frameData) {
  for (int count = 0; count < kFrameEnQueueRetryTimes; count++) {
    if (frameImageQueue_.Push(frameData)) return ACLLITE_OK;
    usleep(kDecodeQueueOpWait);
  }
  MS_LOG(ERROR) << "Video lost decoded image for queue full";

  return ACLLITE_ERROR_VDEC_QUEUE_FULL;
}

// start decoder
void DvppVideo::StartFrameDecoder() {
  if (status_ == DECODE_READY) {
    decodeThread_ = thread(FrameDecodeThreadFunction, (void *)this);
    decodeThread_.detach();

    status_ = DECODE_START;
  }
}

// ffmpeg decoder entry
void DvppVideo::FrameDecodeThreadFunction(void *decoderSelf) {
  DvppVideo *thisPtr = (DvppVideo *)decoderSelf;

  aclError aclRet = thisPtr->SetAclContext();
  if (aclRet != ACL_SUCCESS) {
    MS_LOG(ERROR) << "Set frame decoder context failed, errorno: " << aclRet;
    return;
  }
  // start decode until complete
  thisPtr->DecodeH26xFrame();
  if (thisPtr->IsStop()) {
    thisPtr->SetStatus(DECODE_FINISHED);
    return;
  }
  thisPtr->SetStatus(DECODE_FRAME_EXTRACT_FINISHED);
  // when ffmpeg decode finish, send eos to vdec
  shared_ptr<FrameData> videoFrame = make_shared<FrameData>();
  videoFrame->isFinished = true;
  videoFrame->data = nullptr;
  videoFrame->size = 0;
  thisPtr->dvppVdec_->Process(videoFrame, decoderSelf);

  thisPtr->dvppVdec_->DestroyChannel();
  while ((thisPtr->GetStatus() != DECODE_DVPP_FINISHED) && !thisPtr->IsStop()) {
    usleep(kWaitDecodeFinishInterval);
  }
}

// callback of ffmpeg decode frame
AclLiteError DvppVideo::FrameDecodeCallback(void *decoder, void *frameData, int frameSize) {
  if ((frameData == NULL) || (frameSize == 0)) {
    MS_LOG(ERROR) << "Frame data is null";
    return ACLLITE_ERROR_H26X_FRAME;
  }

  // copy data to dvpp memory
  DvppVideo *videoDecoder = (DvppVideo *)decoder;

  void *buffer = CopyDataToDevice(frameData, frameSize, videoDecoder->runMode_, MEMORY_DVPP);
  if (buffer == nullptr) {
    MS_LOG(ERROR) << "Copy frame h26x data to dvpp failed";
    return ACLLITE_ERROR_COPY_DATA;
  }

  shared_ptr<FrameData> videoFrame = make_shared<FrameData>();
  videoDecoder->frameId_++;
  videoFrame->frameId = videoDecoder->frameId_;
  videoFrame->data = buffer;
  videoFrame->size = frameSize;
  // decode data by dvpp vdec
  AclLiteError ret = videoDecoder->dvppVdec_->Process(videoFrame, decoder);
  if (ret != ACLLITE_OK) {
    MS_LOG(ERROR) << "Dvpp vdec process " << videoDecoder->frameId_ << "th frame failed, error: " << ret;
    return ret;
  }
  return ACLLITE_OK;
}

// read decoded frame
AclLiteError DvppVideo::Read(ImageData &image) {
  // return nullptr,if decode fail/finish
  if (status_ == DECODE_ERROR) {
    MS_LOG(ERROR) << "Read failed for decode failed";
    return ACLLITE_ERROR_VIDEO_DECODER_STATUS;
  }

  if (status_ == DECODE_FINISHED) {
    MS_LOG(INFO) << "No frame to read for decode finished";
    return ACLLITE_ERROR_DECODE_FINISH;
  }
  // start decode if status is ok
  if (status_ == DECODE_READY) {
    StartFrameDecoder();
    usleep(kDecodeQueueOpWait);
  }
  // read frame from decode queue
  bool noWait = (status_ == DECODE_DVPP_FINISHED);
  shared_ptr<ImageData> frame = FrameImageOutQueue(noWait);
  if (noWait && (frame == nullptr)) {
    SetStatus(DECODE_FINISHED);
    MS_LOG(INFO) << "No frame to read anymore";
    return ACLLITE_ERROR_DECODE_FINISH;
  }

  if (frame == nullptr) {
    MS_LOG(ERROR) << "Empty frame image to read";
    return ACLLITE_ERROR_READ_EMPTY;
  }

  image.format = frame->format;
  image.width = frame->width;
  image.height = frame->height;
  image.alignWidth = frame->alignWidth;
  image.alignHeight = frame->alignHeight;
  image.size = frame->size;
  image.data = frame->data;

  return ACLLITE_OK;
}

shared_ptr<ImageData> DvppVideo::FrameImageOutQueue(bool noWait) {
  shared_ptr<ImageData> image = frameImageQueue_.Pop();

  if (noWait || (image != nullptr)) return image;

  for (int count = 0; count < kQueueOpRetryTimes - 1; count++) {
    usleep(kDecodeQueueOpWait);

    image = frameImageQueue_.Pop();
    if (image != nullptr) return image;
  }

  return nullptr;
}

// YUV data write to a file
void DvppVideo::SaveYuvFile(FILE *const fd, const ImageData &frame) {
  uint8_t *addr = (uint8_t *)frame.data.get();
  uint32_t imageSize = frame.width * frame.height * 3 / 2;  // Size = width * height * 3 / 2
  int32_t ret = ACLLITE_OK;
  uint8_t *outImageBuf = nullptr;
  uint32_t outWidthStride = frame.alignWidth;
  uint32_t outHeightStride = frame.alignHeight;

  if (runMode_ == ACL_HOST) {
    // malloc host memory
    ret = aclrtMallocHost((void **)&outImageBuf, imageSize);
    if (ret != ACL_SUCCESS) {
      MS_LOG(ERROR) << "Chn " << channelId_ << " malloc host memory " << imageSize << " failed, error code " << ret;
      return;
    }
  }

  if ((frame.width == outWidthStride) && (frame.height == outHeightStride)) {
    if (runMode_ == ACL_HOST) {
      // copy device data to host
      ret = aclrtMemcpy(outImageBuf, imageSize, addr, imageSize, ACL_MEMCPY_DEVICE_TO_HOST);
      if (ret != ACL_SUCCESS) {
        MS_LOG(ERROR) << "Chn " << channelId_ << " Copy aclrtMemcpy " << imageSize
                      << " from device to host failed, error code " << ret;
        return;
      }

      fwrite(outImageBuf, 1, imageSize, fd);
      aclrtFreeHost(outImageBuf);
    } else {
      fwrite(addr, imageSize, 1, fd);
    }
  } else {
    if (runMode_ == ACL_HOST) {
      if (outImageBuf == NULL) {
        return;
      }
      // Copy valid Y data
      for (uint32_t i = 0; i < frame.height; i++) {
        ret = aclrtMemcpy(outImageBuf + i * frame.width, frame.width, addr + i * outWidthStride, frame.width,
                          ACL_MEMCPY_DEVICE_TO_HOST);
        if (ret != ACL_SUCCESS) {
          MS_LOG(ERROR) << "Chn " << channelId_ << " Copy aclrtMemcpy " << imageSize
                        << " from device to host failed, error code " << ret;
          aclrtFreeHost(outImageBuf);
          return;
        }
      }
      // Copy valid UV data
      for (uint32_t i = 0; i < frame.height / 2; i++) {
        ret = aclrtMemcpy(outImageBuf + i * frame.width + frame.width * frame.height, frame.width,
                          addr + i * outWidthStride + outWidthStride * outHeightStride, frame.width,
                          ACL_MEMCPY_DEVICE_TO_HOST);
        if (ret != ACL_SUCCESS) {
          MS_LOG(ERROR) << "Chn " << channelId_ << " Copy aclrtMemcpy " << imageSize
                        << " from device to host failed, error code " << ret;
          aclrtFreeHost(outImageBuf);
          return;
        }
      }

      fwrite(outImageBuf, 1, imageSize, fd);
      aclrtFreeHost(outImageBuf);
    } else {
      // Crop the invalid data, then write the valid data to a file
      uint8_t *outImageBuf = (uint8_t *)malloc(imageSize);
      if (outImageBuf == NULL) {
        MS_LOG(ERROR) << "Chn " << channelId_ << " Malloc failed";
        return;
      }
      // Copy valid Y data
      for (uint32_t i = 0; i < frame.height; i++) {
        memcpy(outImageBuf + i * frame.width, addr + i * outWidthStride, frame.width);
      }
      // Copy valid UV data
      for (uint32_t i = 0; i < frame.height / 2; i++) {
        memcpy(outImageBuf + i * frame.width + frame.width * frame.height,
               addr + i * outWidthStride + outWidthStride * outHeightStride, frame.width);
      }

      fwrite(outImageBuf, 1, imageSize, fd);
      free(outImageBuf);
    }
  }
  return;
}

AclLiteError DvppVideo::DumpFrame() {
  AclLiteError ret = ACLLITE_OK;
  auto frame = std::make_shared<ImageData>();
  int frameCnt = 0;
  while (1) {
    ret = Read(*frame);
    if (ret != ACLLITE_OK) {
      if (ret == ACLLITE_ERROR_DECODE_FINISH) {
        MS_LOG(INFO) << "Dump all " << frameCnt << " frames to " << output_;
        return ACLLITE_OK;
      } else {
        MS_LOG(ERROR) << "Dump " << frameCnt << "td frame failed";
        return ret;
      }
    }
    frameCnt++;
    std::string full_path = output_ + "/" + "frame_" + std::to_string(frameCnt) + ".yuv";
    MS_LOG(INFO) << "Dump the " << frameCnt << "th frame to " << full_path;
    FILE *outFileFp = fopen(full_path.c_str(), "wb+");
    SaveYuvFile(outFileFp, *frame);
    fflush(outFileFp);
    fclose(outFileFp);
  }
}

AclLiteError DvppVideo::SetAclContext() {
  if (context_ == nullptr) {
    MS_LOG(ERROR) << "Video decoder context is null";
    return ACLLITE_ERROR_SET_ACL_CONTEXT;
  }

  aclError ret = aclrtSetCurrentContext(context_);
  if (ret != ACL_SUCCESS) {
    MS_LOG(ERROR) << "Video decoder set context failed, error: " << ret;
    return ACLLITE_ERROR_SET_ACL_CONTEXT;
  }

  return ACLLITE_OK;
}

AclLiteError DvppVideo::Close() {
  DestroyResource();
  return ACLLITE_OK;
}
