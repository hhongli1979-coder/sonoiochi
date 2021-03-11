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
#include "semaphore.h"
#include "ps/common/common.h"
#include "mindarmour/secure_protocol/secret_sharing.h"


namespace mindspore{
namespace mindarmour{
using namespace ps;
constexpr int SHARE_MAX_SIZE = 256;

template <typename T>
class StringNew{
  public:
    StringNew(size_t size = 0) {
      length = size;
      if(0 != length) {
        str = new T[sizeof(T)*length];
      } else {
        str = nullptr;
      }
    }
    size_t getSize() {return length;}
    T* getData(size_t size) {
      length = size;
      if(0 != length) {
        str = new T[sizeof(T)*length]; 
      } 
      return str;
    }
    T* getData() {return str;}
    ~StringNew() {if(nullptr != str) delete[] str; str = nullptr; length = 0;}
    StringNew &operator=(const StringNew &str0)  {
      if(this == &str0) return *this;
      if (nullptr != str) {delete[] str; str = nullptr;}
      length = str0.length;
      str = new T[sizeof(T)*length];
      memcpy(str, str0.str, sizeof(T)*length);
      return *this;
    }
    StringNew(const StringNew &str0) {
      length = str0.length;
      str = new T[sizeof(T)*length];
      memcpy(str, str0.str, sizeof(T)*length);
    }

  private:
    T *str;
    size_t length;
};

struct clientshare_str{
  string fl_id;
  StringNew<unsigned char> share;
  int index;
};

struct CipherPublicPara{
  int t;
  int g;  
  unsigned char prime[PRIME_MAX_LEN];
  unsigned char p[SECRET_MAX_LEN];
};

template <typename T1>
void CreateArray(StringNew<T1>* newData, size_t size, const flatbuffers::Vector<T1>* fbs_arr){
  T1 *arr = newData->getData(size);
  for (size_t i=0; i<size; i++) {
    T1 cur_char = fbs_arr->Get(i);
    arr[i] = cur_char;
  }
}

class CipherMgr{
 public:
  static CipherMgr &GetInstance(){
    static CipherMgr instance;
    return instance;
  }

  std::map<std::string, std::vector<float>>& GetNoiseMasks();
  bool GetNoiseMasksSum(std::vector<float> & result);
  bool Init(const CipherPublicPara& param, size_t time_out_mutex_=10000000000, size_t client_num_need_=6, float share_clients_ratio_=0.9, float clientlist_num_ratio_ = 0.7);
  void Cipher(const std::string &url);
  bool Check();
  bool ExchangeKeys(const int cur_iterator, std::string next_req_time,
                    const RequestExchangeKeys *exchange_keys_req, std::shared_ptr<FBBuilder> exchange_keys_resp_builder);
  void BuildExchangeKeysRsp(std::shared_ptr<FBBuilder> exchange_keys_resp_builder, const ResponseCode retcode, const std::string &reason,
                            const std::string &next_req_time, const int iteration);
  std::map<std::string, std::vector<StringNew<unsigned char>>> getPublicKeysList();
  bool GetKeys(const int cur_iterator, std::string next_req_time, const GetExchangeKeys *get_exchange_keys_req, std::shared_ptr<FBBuilder> get_exchange_keys_resp_builder);
  void BuildGetKeys(std::shared_ptr<FBBuilder> fbb, const ResponseCode retcode, const int iteration, const std::string &next_req_time, bool is_good);
  void clearGetKeys();
  void BuildShareSecretsRsp(std::shared_ptr<FBBuilder> share_secrets_resp_builder, const ResponseCode retcode,
                            const string &reason, const string &next_req_time, const int iteration);
  void BuildGetSecretsRsp(std::shared_ptr<FBBuilder> get_secrets_resp_builder, const ResponseCode retcode, const int iteration, std::string next_req_time, std::vector<flatbuffers::Offset<mindspore::schema::ClientShare>> *encrypted_shares);
  void ClearShareSecrets();
  bool ShareSecrets(const RequestShareSecrets *share_secrets_req, std::shared_ptr<FBBuilder> share_secrets_resp_builder, const string next_req_time);
  bool GetSecrets(const GetShareSecrets *get_secrets_req, std::shared_ptr<FBBuilder> get_secrets_resp_builder, std::string next_req_time);

  bool ReconstructSecrets(const int cur_iterator, std::string next_req_time, const SendReconstructSecret *reconstruct_secret_req,
                          std::shared_ptr<FBBuilder> reconstruct_secret_resp_builder, 
                          const std::vector<std::string> & client_list);
  void BuildReconstructSecretsRsp(std::shared_ptr<FBBuilder> fbb, const ResponseCode retcode, const std::string &reason, const int iteration, const std::string &next_req_time);
  size_t getReconstructSecretsNum();
  void clearReconstructSecrets();
  bool ReconstructSecretsGenNoise(const std::vector<string>& client_list);

  CipherPublicPara * GetPublicParams() {
    return &publicparam_;
  }
  float GetClientNumRatio() {
    return clientlist_num_ratio_;
  }

 private:
  CipherMgr() = default;
  ~CipherMgr() = default;
  CipherMgr(const CipherMgr &) = delete;
  CipherMgr &operator=(const CipherMgr &) = delete;
  bool isGoodRequest_reconstructsecrets(){return (reconstruct_clients_num_need_ <= share_clients_num_need_) && (secrets_minnums_ < reconstruct_clients_num_need_);}

  std::map<std::string, std::vector<StringNew<unsigned char>>> record_public_keys_;
  size_t count_client_num_;
  std::map<std::string,std::vector<clientshare_str>> reconstruct_secret_list_;
  std::vector<std::string> clients_reconstruct_;
  std::vector<std::string> clients_sharesecrets_;
  
  size_t share_clients_num_need_; 
  size_t reconstruct_clients_num_need_; 
  size_t secrets_minnums_; 
  size_t client_num_need_; 
  size_t share_clients_num_;
  float clientlist_num_ratio_;
  size_t featuremap_;

  std::map<std::string, std::vector<clientshare_str>> encrypted_shares_all_;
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
  std::vector<Share *>shares_;
};
}  //namespace mindarmour
}  //namespace mindspore

#endif  // MINDSPORE_CIPHER_MGR_H
