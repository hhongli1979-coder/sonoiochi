/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_KASH_SHA256_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_KASH_SHA256_H_

#include <string>
#include <vector>
#include <iterator>
#include <sstream>
#include <iomanip>
#include <iostream>
namespace mindspore {
namespace sha256 {
void processInner(std::vector<uint8_t> &block, std::vector<uint32_t> &hash);

const uint32_t hash_[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                           0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
const uint32_t constant_[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
    0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
    0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
    0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
    0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
    0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

inline uint32_t ch(uint32_t x, uint32_t y, uint32_t z) {
  return (x & y) ^ ((~x) & z); 
}
inline uint32_t ma(uint32_t x, uint32_t y, uint32_t z) {
  return (x & y) ^ (x & z) ^ (y & z);
}
inline uint32_t sigma0(uint32_t x) {
  return (x >> 2 | x << 30) ^ (x >> 13 | x << 19) ^ (x >> 22 | x << 10);
}
inline uint32_t sigma1(uint32_t x) {
  return (x >> 6 | x << 26) ^ (x >> 11 | x << 21) ^ (x >> 25 | x << 7);
}
inline uint32_t sigma2(uint32_t x) {
  return (x >> 7 | x << 25) ^ (x >> 18 | x << 14) ^ (x >> 3);
}
inline uint32_t sigma3(uint32_t x) {
  return (x >> 17 | x << 15) ^ (x >> 19 | x << 13) ^ (x >> 10);
}

bool fill(std::vector<unsigned char> &message) {
  std::cout << "message  " << message.size() << std::endl;
  if (message.empty()) {
    return false;
  }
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
  std::cout << "fill  " << message.size() << std::endl;
  return true;
}

std::vector<uint32_t> process(std::vector<uint8_t> message) {
  std::vector<uint32_t> hash(hash_, hash_+ 8);
  for (size_t i = 0; i < message.size(); i += 64) {
    std::vector<uint8_t> block(message.begin() + i, message.begin() + i + 64);
    processInner(block, hash);
  }
  std::cout << "hash  " << message.size() << std::endl;
  for (size_t i=0; i<8; i++) {
    std::cout << hash[i] << " ";
  }
  std::cout << std::endl;
  return hash;
}

void processInner(std::vector<uint8_t> &block, std::vector<uint32_t> &hash) {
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

  uint32_t a = hash[0];
  uint32_t b = hash[1];
  uint32_t c = hash[2];
  uint32_t d = hash[3];
  uint32_t e = hash[4];
  uint32_t f = hash[5];
  uint32_t g = hash[6];
  uint32_t h = hash[7];
  for (size_t i = 0; i < 64; ++i) {
    uint32_t temp1 = w[i] + constant_[i] + h + sigma1(e) + ch(e, f, g);
    uint32_t temp2 = sigma0(a) + ma(a, b, c);
    h = g;
    g = f;
    f = e;
    e = d + temp1;
    d = c;
    c = b;
    b = a;
    a = temp1 + temp2;   
  }
  hash[0] += a;
  hash[1] += b;
  hash[2] += c;
  hash[3] += d;
  hash[4] += e;
  hash[5] += f;
  hash[6] += g;
  hash[7] += h;
}

template <typename InIter>
void output_hex(InIter first, InIter last, std::ostream& os) {
    os.setf(std::ios::hex, std::ios::basefield);
    while (first != last) {
        os.width(2);
        os.fill('0');
        os << static_cast<unsigned int>(*first);
        ++first;
    }
    os.setf(std::ios::dec, std::ios::basefield);
}

template <typename InIter>
void bytes_to_hex_string(InIter first, InIter last, std::string& hex_str) {
    std::ostringstream oss;
    output_hex(first, last, oss);
    hex_str.assign(oss.str());
}

void convertToString(std::vector<uint32_t> &input, std::string &output) {
  std::vector<uint8_t> hash;
  for (auto iter = input.begin(); iter != input.end(); ++iter) {
    for (size_t i = 0; i < 4; ++i) {
      hash.push_back(static_cast<uint8_t>(((*iter) >> (24 - 8 * i)) & 0xff));
    }
  }
  bytes_to_hex_string(hash.begin(), hash.end(), output);
}

/*void convertToString(std::vector<uint32_t> &input, std::string &output) {
  std::vector<uint8_t> hash;
  for (auto iter = input.begin(); iter != input.end(); ++iter) {
    for (size_t i = 0; i < 4; ++i) {
      hash.push_back(static_cast<uint8_t>(*iter) >> (24 - 8 * i));
    }
  }
  std::ostringstream oss;
  oss << std::hex;
  for (auto iter = hash.begin(); iter != hash.end(); ++iter) {
    oss << std::setw(2) << std::setfill('0') << static_cast<unsigned short>(*iter);
  }
  output.assign(oss.str());
}*/

}  // namespace sha256
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_KASH_SHA256_H_
