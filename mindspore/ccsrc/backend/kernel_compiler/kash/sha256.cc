/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "sha256.h"

namespace mindspore {
bool Sha256::LoadFile(std::string path) {  
  std::ifstream bin_stream(path, std::ios::binary);
  if (!bin_stream.is_open()) {
    return false;
  } 
  std::vector<unsigned char> bin_data((std::istreambuf_iterator<char>(bin_stream)), std::istreambuf_iterator<char>());
  message_.assign(bin_data.begin(), bin_data.end());
  if (message_.empty()) {
    return false;
  }
  return true;
}

void Sha256::Encrypt() {
  Fill(message_);
  std::vector<uint32_t> hash(hash_, hash_+ 8);
  for (size_t i = 0; i < message_.size(); i += 64) {
    std::vector<uint8_t> block(message_.begin() + i, message_.begin() + i + 64);
    ProcessInner(block, hash);
  }
  ConvertToString(hash, hex_string_);
}

std::string Sha256::GetHexString() {
  return hex_string_;
}

void Sha256::Fill(std::vector<unsigned char> &message) {
  uint64_t size_orig = message.size() * 8;
  size_t remains = message.size() % 64;
  size_t size_fill = (remains < 56) ? (56 - remains) : (64 - remains + 56);
  message.push_back(0x80);
  for (size_t i = 1; i < size_fill; ++i) {
    message.push_back(0x00);
  }
  for (size_t i = 1; i <= 8; ++i) {
    uint8_t tmp = static_cast<uint8_t>((size_orig >> (64 - 8 * i)) & 0xff);
    message.push_back(tmp);
  }
}

void Sha256::ProcessInner(std::vector<uint8_t> &block, std::vector<uint32_t> &hash) {
  std::vector<uint32_t> w(64, 0);
  for (size_t i = 0; i < 16; ++i) {
    w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
           (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
           (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
           (static_cast<uint32_t>(block[i * 4 + 3]));
  }
  for (size_t i = 16; i < 64; ++i) {
    w[i] = sigma3(w[i - 2]) + w[i - 7] + sigma2(w[i - 15]) + w[i - 16];
  }

  std::vector<uint32_t> temp(hash);
  for (size_t i = 0; i < 64; ++i) {
    uint32_t t1 = w[i] + constant_[i] + temp[7] + sigma1(temp[4]) + ch(temp[4], temp[5], temp[6]);
    uint32_t t2 = sigma0(temp[0]) + ma(temp[0], temp[1], temp[2]);
    temp[7] = temp[6];
    temp[6] = temp[5];
    temp[5] = temp[4];
    temp[4] = temp[3] + t1;
    temp[3] = temp[2];
    temp[2] = temp[1];
    temp[1] = temp[0];
    temp[0] = t1 + t2;
  }
  for (size_t i = 0; i < hash.size(); ++i) {
    hash[i] += temp[i];
  }
}

void Sha256::ConvertToString(std::vector<uint32_t> &input, std::string &output) {
  std::vector<uint8_t> hash;
  for (auto iter = input.begin(); iter != input.end(); ++iter) {
    for (size_t i = 0; i < 4; ++i) {
      hash.push_back(static_cast<uint8_t>(((*iter) >> (24 - 8 * i)) & 0xff));
    }
  }
  std::ostringstream oss;
  oss << std::hex;
  for (auto iter = hash.begin(); iter != hash.end(); ++iter) {
    oss << std::setw(2) << std::setfill('0') << static_cast<unsigned int>(*iter);
  }
  output.assign(oss.str());
}
}  // namespace mindspore