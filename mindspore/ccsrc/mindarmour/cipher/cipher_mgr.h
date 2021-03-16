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

#ifndef MINDSPORE_CIPHER_MGR_H
#define MINDSPORE_CIPHER_MGR_H

#include <gmp.h>
#include <semaphore.h>
#include <utility>
#include <algorithm>
#include <map>
#include <vector>
#include <string>
#include <memory>
#include "utils/log_adapter.h"
#include "ps/common/common.h"
#include "ps/server/meta_storage.h"
#include "mindarmour/secure_protocol/secret_sharing.h"

namespace mindspore {
namespace mindarmour {
// using namespace ps;
constexpr int SHARE_MAX_SIZE = 256;

struct clientshare_str {
  string fl_id;
  std::vector<unsigned char> share;
  int index;
};

struct CipherPublicPara {
  int t;
  int g;
  unsigned char prime[PRIME_MAX_LEN];
  unsigned char p[SECRET_MAX_LEN];
  float dp_eps;
  float dp_delta;
  float dp_norm_clip;
  int encrypt_type;
};

template <typename T1>
void CreateArray(std::vector<T1> *newData, const flatbuffers::Vector<T1> &fbs_arr) {
  size_t size = newData->size();
  for (size_t i = 0; i < size; ++i) {
    newData->at(i) = fbs_arr.Get(i);
  }
}

class CipherMgr {
 public:
  static CipherMgr &GetInstance() {
    static CipherMgr instance;
    return instance;
  }

  std::map<std::string, std::vector<float>> &GetNoiseMasks();
  // bool GetNoiseMasksSum(std::vector<float> &result);
  bool Init(const CipherPublicPara &param, size_t time_out_mutex_ = 10000000000, size_t client_num_need_ = 6,
            float share_clients_ratio_ = 0.9, float clientlist_num_ratio_ = 0.7);
  void Cipher(const std::string &url);
  bool Check_Parames();
  bool ExchangeKeys(const int cur_iterator, const std::string &next_req_time,
                    const schema::RequestExchangeKeys *exchange_keys_req,
                    std::shared_ptr<ps::FBBuilder> exchange_keys_resp_builder);
  void BuildExchangeKeysRsp(std::shared_ptr<ps::FBBuilder> exchange_keys_resp_builder,
                            const schema::ResponseCode retcode, const std::string &reason,
                            const std::string &next_req_time, const int iteration);
  // std::map<std::string, std::vector<std::vector<unsigned char>>> getPublicKeysList();
  bool GetKeys(const int cur_iterator, const std::string &next_req_time,
               const schema::GetExchangeKeys *get_exchange_keys_req,
               std::shared_ptr<ps::FBBuilder> get_exchange_keys_resp_builder);
  void BuildGetKeys(std::shared_ptr<ps::FBBuilder> fbb, const schema::ResponseCode retcode, const int iteration,
                    const std::string &next_req_time, bool is_good);
  void ClearKeys();
  void BuildShareSecretsRsp(std::shared_ptr<ps::FBBuilder> share_secrets_resp_builder,
                            const schema::ResponseCode retcode, const string &reason, const string &next_req_time,
                            const int iteration);
  void BuildGetSecretsRsp(std::shared_ptr<ps::FBBuilder> get_secrets_resp_builder, const schema::ResponseCode retcode,
                          const int iteration, std::string next_req_time,
                          std::vector<flatbuffers::Offset<mindspore::schema::ClientShare>> *encrypted_shares);
  void ClearShareSecrets();
  bool ShareSecrets(const int cur_iterator, const schema::RequestShareSecrets *share_secrets_req,
                    std::shared_ptr<ps::FBBuilder> share_secrets_resp_builder, const string next_req_time);
  bool GetSecrets(const schema::GetShareSecrets *get_secrets_req,
                  std::shared_ptr<ps::FBBuilder> get_secrets_resp_builder, const std::string &next_req_time);

  bool ReconstructSecrets(const int cur_iterator, const std::string &next_req_time,
                          const schema::SendReconstructSecret *reconstruct_secret_req,
                          std::shared_ptr<ps::FBBuilder> reconstruct_secret_resp_builder,
                          const std::vector<std::string> &client_list);
  void BuildReconstructSecretsRsp(std::shared_ptr<ps::FBBuilder> fbb, const schema::ResponseCode retcode,
                                  const std::string &reason, const int iteration, const std::string &next_req_time);
  // size_t getReconstructSecretsNum();
  void ClearReconstructSecrets();
  bool ReconstructSecretsGenNoise(const std::vector<string> &client_list);

  CipherPublicPara *GetPublicParams() { return &publicparam_; }
  float GetClientNumRatio() { return clientlist_num_ratio_; }

  size_t share_clients_num_need_;
  size_t reconstruct_clients_num_need_;
  size_t client_num_need_;

 private:
  CipherMgr() = default;
  ~CipherMgr() = default;
  CipherMgr(const CipherMgr &) = delete;
  CipherMgr &operator=(const CipherMgr &) = delete;
  void RegisterClass();

  void GetClientSharesFromServer(const char *list_name,
                                 std::map<std::string, std::vector<clientshare_str>> *clients_shares_list);
  void GetClientListFromServer(const char *list_name, std::vector<std::string> *clients_list);
  void GetClientKeysFromServer(const char *list_name,
                               std::map<std::string, std::vector<std::vector<unsigned char>>> *clients_keys_list);
  void UpdateClientToServer(const char *list_name, const std::string &fl_id);
  void UpdateClientKeyToServer(const char *list_name, const std::string &fl_id,
                               const std::vector<std::vector<unsigned char>> &cur_public_key);
  void UpdateClientShareToServer(
    const char *list_name, const std::string &fl_id,
    const flatbuffers::Vector<flatbuffers::Offset<mindspore::schema::ClientShare>> *shares);
  bool GetSymbol(const std::string &str1, const std::string &str2);
  bool MallocShares(std::vector<Share *> *shares_tmp);
  void DeleteShares(std::vector<Share *> *shares_tmp);
  void ConvertSharesToShares(const std::map<std::string, std::vector<clientshare_str>> &src,
                             std::map<std::string, std::vector<clientshare_str>> *des);
  void GetSuvNoise(const std::vector<std::string> &clients_share_list,
                   const std::map<std::string, std::vector<std::vector<unsigned char>>> &record_public_keys,
                   const string &fl_id, std::vector<float> *noise, char *secret, int length);

  float dp_eps_;
  float dp_delta_;
  float dp_norm_clip_;
  int encrypt_type_;

  size_t secrets_minnums_;
  float clientlist_num_ratio_;
  size_t featuremap_;

  std::map<std::string, std::vector<float>> client_keys_;

  std::mutex share_mutex_;
  std::mutex exchange_mutex_;
  std::mutex restruct_mutex_;
  std::mutex client_mutex_;
  std::mutex mtx_;
  std::condition_variable cv_;
  bool keys_ready_;
  size_t time_out_mutex_;

  CipherPublicPara publicparam_;
};
}  // namespace mindarmour
}  // namespace mindspore

#endif  // MINDSPORE_CIPHER_MGR_H
