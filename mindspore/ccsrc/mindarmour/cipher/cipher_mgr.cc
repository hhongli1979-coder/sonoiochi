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

#include "cipher_mgr.h"
#include <algorithm>
#include "openssl/rand.h"
#include "mindarmour/secure_protocol/random.h"
#include "mindarmour/secure_protocol/key_agreement.h"

namespace mindspore {
namespace mindarmour {
using namespace ps;
bool CipherMgr::Init(const CipherPublicPara &param, size_t time_out_mutex, size_t client_num_need,
                     float share_clients_ratio, float clientlist_num_ratio) {
  int return_num = 0;
  return_num = memcpy_s(publicparam_.prime, PRIME_MAX_LEN, param.prime, PRIME_MAX_LEN);
  return_num = memcpy_s(publicparam_.p, SECRET_MAX_LEN, publicparam_.p, SECRET_MAX_LEN);
  if (return_num != 0) {
    return false;
  }
  publicparam_.g = param.g;
  publicparam_.t = param.t;
  secrets_minnums_ = param.t;
  client_num_need_ = client_num_need;
  share_clients_num_need_ = size_t(client_num_need * share_clients_ratio);
  clientlist_num_ratio_ = clientlist_num_ratio;
  reconstruct_clients_num_need_ = secrets_minnums_ + 1;
  time_out_mutex_ = time_out_mutex;
  keys_ready_ = false;
  featuremap_ = 10;  // todo change.
  count_client_num_ = 0;

  if (shares_.size() == 0) {
    std::unique_lock<std::mutex> lock_1(restruct_mutex_);
    for (size_t i = 0; i < secrets_minnums_; i++) {
      Share *share_i = new Share;
      if (share_i == nullptr) {
        MS_LOG(ERROR) << "shares_ " << i << " memory to cipher is invalid.";
        return false;
      }
      share_i->data = new unsigned char[SHARE_MAX_SIZE];
      if (share_i->data == nullptr) {
        MS_LOG(ERROR) << "shares_'s data " << i << " memory to cipher is invalid.";
        return false;
      }
      share_i->index = 0;
      share_i->len = SHARE_MAX_SIZE;
      shares_.push_back(share_i);
    }
    lock_1.unlock();
  }

  return true;
}

bool CipherMgr::Check() {
  bool flag = true;
  if (secrets_minnums_ < 1) {
    flag = false;
  }

  return flag;
}

void CipherMgr::Cipher(const std::string &uri) {
  MS_LOG(INFO) << "Cipher " << uri;
  sleep(3);
  return;
}

std::map<std::string, std::vector<float>> &CipherMgr::GetNoiseMasks() {
  std::unique_lock<std::mutex> lck(mtx_);
  while (!keys_ready_) cv_.wait(lck);
  return client_keys_;
}

// defination a null vector
bool CipherMgr::GetNoiseMasksSum(std::vector<float> &result) {
  std::unique_lock<std::mutex> lck(mtx_);
  while (!keys_ready_) cv_.wait(lck);

  float sum[featuremap_] = {0.0};
  std::map<std::string, std::vector<float>>::iterator iter;
  for (iter = client_keys_.begin(); iter != client_keys_.end(); iter++) {
    for (size_t i = 0; i < featuremap_; i++) {
      sum[i] += iter->second[i];
    }
  }
  for (size_t i = 0; i < featuremap_; i++) {
    result.push_back(sum[i]);
  }

  return true;
}

void CipherMgr::BuildShareSecretsRsp(std::shared_ptr<FBBuilder> share_secrets_resp_builder, const ResponseCode retcode,
                                     const string &reason, const string &next_req_time, const int iteration) {
  const int rsp_retcode = retcode;
  auto rsp_reason = share_secrets_resp_builder->CreateString(reason);
  auto rsp_next_req_time = share_secrets_resp_builder->CreateString(next_req_time);
  int rsp_iteration = iteration;
  auto share_secrets_rsp =
    CreateResponseShareSecrets(*share_secrets_resp_builder, rsp_retcode, rsp_reason, rsp_next_req_time, rsp_iteration);
  share_secrets_resp_builder->Finish(share_secrets_rsp);

  return;
}

void CipherMgr::ClearShareSecrets() {
  share_mutex_.lock();
  encrypted_shares_all_.clear();
  share_clients_num_ = 0;
  share_mutex_.unlock();
}

bool CipherMgr::ShareSecrets(const RequestShareSecrets *share_secrets_req,
                             std::shared_ptr<FBBuilder> share_secrets_resp_builder, const string next_req_time) {
  bool return_flag = true;

  if (share_secrets_req == nullptr) {  // fbs data is null; sever system can't get right data.
    BuildShareSecretsRsp(share_secrets_resp_builder, ResponseCode_SystemError, ("fbs is null"), next_req_time, 0);
    return false;
  }
  if (share_clients_num_need_ <= share_clients_num_) {  // share client num is full;
    BuildShareSecretsRsp(share_secrets_resp_builder, ResponseCode_OutOfTime, ("share client num is full"),
                         next_req_time, 0);
    return false;
  }
  if (share_clients_num_need_ <= secrets_minnums_) {  // share_clients_num_need_ must larger than secrets_minums
    BuildShareSecretsRsp(share_secrets_resp_builder, ResponseCode_RequestError, ("share_clients_num_need_ is invalid"),
                         next_req_time, 0);
    return false;
  }
  int iteration = share_secrets_req->iteration();
  string timestemp = share_secrets_req->timestemp()->str();
  std::string fl_id_src = share_secrets_req->fl_id()->str();
  const flatbuffers::Vector<flatbuffers::Offset<mindspore::schema::ClientShare>> *encrypted_shares =
    (share_secrets_req->encrypted_shares());
  int size_shares = encrypted_shares->size();

  if (find(clients_sharesecrets_.begin(), clients_sharesecrets_.end(), fl_id_src) !=
      clients_sharesecrets_.end()) {  // the client is already exists.
    BuildShareSecretsRsp(share_secrets_resp_builder, ResponseCode_RepeatRequest,
                         ("client sharesecret has sended message."), next_req_time, iteration);
  } else {
    std::unique_lock<std::mutex> lock_2(client_mutex_);
    clients_sharesecrets_.push_back(fl_id_src);  // add client to clients_sharesecrets_
    lock_2.unlock();
    std::unique_lock<std::mutex> lock(share_mutex_);

    // push items to map vector.
    for (int index = 0; index < size_shares; index++) {
      // new item
      clientshare_str new_clientshare;
      new_clientshare.fl_id = fl_id_src;
      new_clientshare.index = (*encrypted_shares)[index]->index();
      auto share = (*encrypted_shares)[index]->share();
      size_t length_share = share->size();
      unsigned char *data = new_clientshare.share.getData(length_share);
      int return_num = memcpy_s(data, length_share, share->data(), length_share);
      if (return_num != 0) {
        return_flag = false;
        MS_LOG(ERROR) << "memcpy error.";
      }

      // add newitem to encrypted_shares_alll
      string fl_id_des = (*encrypted_shares)[index]->fl_id()->str();
      std::map<std::string, std::vector<clientshare_str>>::iterator it = encrypted_shares_all_.find(fl_id_des);
      if (it != encrypted_shares_all_.end()) {
        (it->second).push_back(new_clientshare);
      } else {
        std::vector<clientshare_str> client_shares;
        client_shares.push_back(new_clientshare);
        encrypted_shares_all_[fl_id_des] = client_shares;
      }
    }
    share_clients_num_++;  // record the current number of clients.
    // unlock share mutex
    lock.unlock();

    BuildShareSecretsRsp(share_secrets_resp_builder, ResponseCode_SucNotReady, ("OK"), next_req_time, iteration);
  }
  return return_flag;
}

void CipherMgr::BuildGetSecretsRsp(std::shared_ptr<FBBuilder> get_secrets_resp_builder, ResponseCode retcode,
                                   int iteration, std::string next_req_time,
                                   std::vector<flatbuffers::Offset<mindspore::schema::ClientShare>> *encrypted_shares) {
  int rsp_retcode = retcode;
  int rsp_iteration = iteration;
  auto rsp_next_req_time = get_secrets_resp_builder->CreateString(next_req_time);
  if (encrypted_shares == 0) {
    auto get_secrets_rsp =
      CreateReturnShareSecrets(*get_secrets_resp_builder, rsp_retcode, rsp_iteration, 0, rsp_next_req_time);
    get_secrets_resp_builder->Finish(get_secrets_rsp);
  } else {
    auto encrypted_shares_rsp = get_secrets_resp_builder->CreateVector(*encrypted_shares);
    auto get_secrets_rsp = CreateReturnShareSecrets(*get_secrets_resp_builder, rsp_retcode, rsp_iteration,
                                                    encrypted_shares_rsp, rsp_next_req_time);
    get_secrets_resp_builder->Finish(get_secrets_rsp);
  }

  return;
}

bool CipherMgr::GetSecrets(const GetShareSecrets *get_secrets_req, std::shared_ptr<FBBuilder> get_secrets_resp_builder,
                           std::string next_req_time) {
  if (get_secrets_req == nullptr) {
    BuildGetSecretsRsp(get_secrets_resp_builder, ResponseCode_SystemError, 0, next_req_time, 0);
    MS_LOG(ERROR) << "GetSecrets: get_secrets_req is nullptr.";
    return false;
  }
  int iteration = get_secrets_req->iteration();
  string timestemp = get_secrets_req->timestemp()->str();
  if (share_clients_num_need_ > share_clients_num_) {
    BuildGetSecretsRsp(get_secrets_resp_builder, ResponseCode_SucNotReady, iteration, next_req_time, 0);
    MS_LOG(ERROR) << "GetSecrets: get_secrets_req is nullptr.";
    return false;
  }

  // serialise clientshares
  std::vector<flatbuffers::Offset<mindspore::schema::ClientShare>> encrypted_shares;
  std::string fl_id_des = get_secrets_req->fl_id()->str();
  if (encrypted_shares_all_.count(fl_id_des) > 0) {
    std::vector<clientshare_str> *clientshares = &(encrypted_shares_all_[fl_id_des]);
    size_t size_shares = clientshares->size();
    if (size_shares <
        (share_clients_num_need_ - 1))  // to client u (has n clients) has share_clients_num_need_ shares_.
    {
      BuildGetSecretsRsp(get_secrets_resp_builder, ResponseCode_SucNotReady, iteration, next_req_time, 0);
      return false;
    } else {
      std::vector<clientshare_str>::iterator ptr_start = clientshares->begin();
      std::vector<clientshare_str>::iterator ptr_end = ptr_start + size_shares;
      for (std::vector<clientshare_str>::iterator ptr = ptr_start; ptr < ptr_end; ptr++) {
        auto one_fl_id = get_secrets_resp_builder->CreateString(ptr->fl_id);
        auto two_share = get_secrets_resp_builder->CreateVector(ptr->share.getData(), ptr->share.getSize());
        auto third_index = ptr->index;
        auto one_clientshare = CreateClientShare(*get_secrets_resp_builder, one_fl_id, two_share, third_index);
        encrypted_shares.push_back(one_clientshare);
      }

      BuildGetSecretsRsp(get_secrets_resp_builder, ResponseCode_SUCCEED, iteration, next_req_time, &encrypted_shares);
      return true;
    }
  } else {  // encrypted_shares_all_ has no shares_ to fl_id client.
    BuildGetSecretsRsp(get_secrets_resp_builder, ResponseCode_RequestError, iteration, next_req_time, 0);
    return false;
  }
}

// about exchange keys
bool CipherMgr::ExchangeKeys(const int cur_iterator, std::string next_req_time,
                             const RequestExchangeKeys *exchange_keys_req,
                             std::shared_ptr<FBBuilder> exchange_keys_resp_builder) {
  if (exchange_keys_req == nullptr || exchange_keys_resp_builder == nullptr) {
    MS_LOG(ERROR) << "Request is nullptr or Response builder is nullptr.";
    std::string reason = "Request is nullptr or Response builder is nullptr.";
    BuildExchangeKeysRsp(exchange_keys_resp_builder, ResponseCode_RequestError, reason, next_req_time, cur_iterator);
    return false;
  }
  size_t cur_clients_num = record_public_keys_.size();
  MS_LOG(INFO) << "client_num_need_ " << client_num_need_;
  MS_LOG(INFO) << "cur_clients_num " << cur_clients_num;
  int iterator = exchange_keys_req->iteration();
  if (iterator == cur_iterator) {
    if (cur_clients_num < client_num_need_) {
      // Gets the members of the deserialized data ： exchange_keys_req
      std::string fl_id = exchange_keys_req->fl_id()->str();
      auto fbs_cpk = exchange_keys_req->c_pk();
      size_t cpk_len = fbs_cpk->size();
      auto fbs_spk = exchange_keys_req->s_pk();
      size_t spk_len = fbs_spk->size();
      // transform fbs (fbs_cpk & fbs_spk) to a vector: public_key
      std::vector<StringNew<unsigned char>> cur_public_key;
      StringNew<unsigned char> cpk;
      StringNew<unsigned char> spk;
      CreateArray<unsigned char>(&cpk, cpk_len, fbs_cpk);
      CreateArray<unsigned char>(&spk, spk_len, fbs_spk);
      cur_public_key.push_back(cpk);
      cur_public_key.push_back(spk);
      // record fl_id & public_key to a map: record_public_key
      if (record_public_keys_.find(fl_id) == record_public_keys_.end()) {  // fl_id is not in record_public_keys_
        std::unique_lock<std::mutex> lock(exchange_mutex_);
        record_public_keys_[fl_id] = cur_public_key;
        lock.unlock();
      } else {
        BuildExchangeKeysRsp(exchange_keys_resp_builder, ResponseCode_RepeatRequest,
                             "The server has received the request, please do not request again.", next_req_time,
                             cur_iterator);
        MS_LOG(ERROR) << "The server has received the request, please do not request again.";
        return false;
      }
      BuildExchangeKeysRsp(exchange_keys_resp_builder, ResponseCode_SucNotReady,
                           "Success, but the server is not ready yet.", next_req_time, cur_iterator);
      MS_LOG(INFO) << "Success, but the server is not ready yet.";
      return true;
    } else {
      BuildExchangeKeysRsp(exchange_keys_resp_builder, ResponseCode_OutOfTime,
                           "The server has received enough requests and refuse this request.", next_req_time,
                           cur_iterator);
      MS_LOG(ERROR) << "The server has received enough requests and refuse this request.";
      return false;
    }
  } else {
    BuildExchangeKeysRsp(exchange_keys_resp_builder, ResponseCode_OutOfTime,
                         "The iteration round of the client does not match the current iteration.", next_req_time,
                         cur_iterator);
    MS_LOG(ERROR) << "The iteration round of the client does not match the current iteration.";
    return false;
  }
}

void CipherMgr::BuildExchangeKeysRsp(std::shared_ptr<FBBuilder> exchange_keys_resp_builder, const ResponseCode retcode,
                                     const std::string &reason, const std::string &next_req_time, const int iteration) {
  auto rsp_reason = exchange_keys_resp_builder->CreateString(reason);
  auto rsp_next_req_time = exchange_keys_resp_builder->CreateString(next_req_time);
  ResponseExchangeKeysBuilder rsp_builder(*(exchange_keys_resp_builder.get()));
  rsp_builder.add_retcode(retcode);
  rsp_builder.add_reason(rsp_reason);
  rsp_builder.add_next_req_time(rsp_next_req_time);
  rsp_builder.add_iteration(iteration);
  auto rsp_exchange_keys = rsp_builder.Finish();
  exchange_keys_resp_builder->Finish(rsp_exchange_keys);
  return;
}

std::map<std::string, std::vector<StringNew<unsigned char>>> CipherMgr::getPublicKeysList() {
  return record_public_keys_;
}

// about get keys
bool CipherMgr::GetKeys(const int cur_iterator, std::string next_req_time, const GetExchangeKeys *get_exchange_keys_req,
                        std::shared_ptr<FBBuilder> get_exchange_keys_resp_builder) {
  if (get_exchange_keys_req == nullptr || get_exchange_keys_resp_builder == nullptr) {
    MS_LOG(ERROR) << "Request is nullptr or Response builder is nullptr.";
    std::string reason = "Request is nullptr or Response builder is nullptr.";
    BuildExchangeKeysRsp(get_exchange_keys_resp_builder, ResponseCode_SystemError, reason, next_req_time, cur_iterator);
    return false;
  }
  size_t cur_clients_num = record_public_keys_.size();
  int iterator = get_exchange_keys_req->iteration();
  std::string fl_id = get_exchange_keys_req->fl_id()->str();
  if (iterator == cur_iterator) {
    if (record_public_keys_.find(fl_id) == record_public_keys_.end()) {
      BuildGetKeys(get_exchange_keys_resp_builder, ResponseCode_RequestError, cur_iterator, next_req_time, false);
      MS_LOG(ERROR) << "The fl_id is not in  record_public_keys_.";
      return false;
    } else if (cur_clients_num < client_num_need_) {
      BuildGetKeys(get_exchange_keys_resp_builder, ResponseCode_SucNotReady, cur_iterator, next_req_time, false);
      MS_LOG(ERROR) << "The server is not ready yet.";
      return false;
    } else {
      BuildGetKeys(get_exchange_keys_resp_builder, ResponseCode_SUCCEED, cur_iterator, next_req_time, true);
      MS_LOG(INFO) << "Request successful, the server wll return the data.";
      // suc_get_keys_client_num += 1;
      return true;
    }
  } else {
    BuildGetKeys(get_exchange_keys_resp_builder, ResponseCode_OutOfTime, cur_iterator, next_req_time, false);
    MS_LOG(ERROR) << "The iteration round of the client does not match the current iteration.";
    return false;
  }
}

void CipherMgr::BuildGetKeys(std::shared_ptr<FBBuilder> fbb, const ResponseCode retcode, const int iteration,
                             const std::string &next_req_time, bool is_good) {
  if (is_good) {
    std::vector<flatbuffers::Offset<ClientPublicKeys>> public_keys_list;
    std::map<std::string, std::vector<StringNew<unsigned char>>>::iterator iter;
    for (iter = record_public_keys_.begin(); iter != record_public_keys_.end(); iter++) {
      // read (fl_id, c_pk, s_pk) from the map: record_public_keys_
      std::string fl_id = iter->first;
      unsigned char *c_pk = iter->second[0].getData();
      size_t c_pk_size = iter->second[0].getSize();
      unsigned char *s_pk = iter->second[1].getData();
      size_t s_pk_size = iter->second[1].getSize();
      //   To serialize the members to a new Table：ClientPublicKeys
      auto fbs_fl_id = fbb->CreateString(fl_id);
      auto fbs_c_pk = fbb->CreateVector(c_pk, c_pk_size);
      auto fbs_s_pk = fbb->CreateVector(s_pk, s_pk_size);
      auto cur_public_key = CreateClientPublicKeys(*fbb, fbs_fl_id, fbs_c_pk, fbs_s_pk);
      public_keys_list.push_back(cur_public_key);
    }
    auto remote_publickeys = fbb->CreateVector(public_keys_list);
    auto fbs_next_req_time = fbb->CreateString(next_req_time);
    ReturnExchangeKeysBuilder rsp_buider(*(fbb.get()));
    rsp_buider.add_retcode(retcode);
    rsp_buider.add_iteration(iteration);
    rsp_buider.add_remote_publickeys(remote_publickeys);
    rsp_buider.add_next_req_time(fbs_next_req_time);
    auto rsp_get_keys = rsp_buider.Finish();
    fbb->Finish(rsp_get_keys);
  } else {
    auto fbs_next_req_time = fbb->CreateString(next_req_time);
    ReturnExchangeKeysBuilder rsp_buider(*(fbb.get()));
    rsp_buider.add_retcode(retcode);
    rsp_buider.add_iteration(iteration);
    rsp_buider.add_next_req_time(fbs_next_req_time);
    auto rsp_get_keys = rsp_buider.Finish();
    fbb->Finish(rsp_get_keys);
  }
  return;
}

// size_t CipherMgr::getGetKeysNum() {return suc_get_keys_client_num;}
void CipherMgr::clearGetKeys() {
  // if (suc_get_keys_client_num != 0)
  //  suc_get_keys_client_num=0;
  std::unique_lock<std::mutex> lock(exchange_mutex_);
  if (record_public_keys_.size() != 0) record_public_keys_.clear();
  lock.unlock();
}

bool getSymbol(std::string str1, std::string str2) {
  if (str1 > str2) {
    return true;
  } else {
    return false;
  }
}

bool CipherMgr::ReconstructSecretsGenNoise(const std::vector<string> &client_list) {
  std::map<std::string, std::vector<clientshare_str>>::iterator iter;

  for (iter = reconstruct_secret_list_.begin(); iter != reconstruct_secret_list_.end(); iter++) {
    // define flag_share: judge we need b or s
    bool flag_share = true;
    const std::string fl_id = iter->first;
    std::vector<std::string>::const_iterator ptr = client_list.begin();
    for (; ptr < client_list.end(); ptr++) {
      if (*ptr == fl_id) {
        flag_share = false;
        break;
      }
    }

    mpz_t prime;
    mpz_init(prime);
    mpz_import(prime, PRIME_MAX_LEN, 1, 1, 0, 0, publicparam_.prime);
    if (iter->second.size() >= secrets_minnums_) {
      // combine private key seed.
      for (size_t i = 0; i < secrets_minnums_; i++) {
        shares_[i]->index = iter->second[i].index;
        shares_[i]->len = iter->second[i].share.getSize();
        memcpy(shares_[i]->data, iter->second[i].share.getData(), shares_[i]->len);
      }
      size_t length;
      char secret[SECRET_MAX_LEN] = {0};
      int noise_length = featuremap_;

      SecretSharing combine(prime);
      combine.Combine((int)secrets_minnums_, shares_, secret, &length);
      length = SECRET_MAX_LEN;

      if (flag_share) {
        std::vector<float> noise(noise_length, 0.0);
        std::vector<std::string>::iterator p_key;
        for (p_key = clients_sharesecrets_.begin(); p_key != clients_sharesecrets_.end(); p_key++) {
          if (*p_key != fl_id) {
            PrivateKey *privKey1 = KeyAgreement::FromPrivateBytes((unsigned char *)secret, length);
            if (privKey1 == NULL) {
              // std::cout <<flag_str<<"error creat privkey1 \n";
              MS_LOG(ERROR) << "create privKey1 success\n";
            }
            StringNew<unsigned char> public_key = record_public_keys_[*p_key][1];
            PublicKey *pubKey1 = KeyAgreement::FromPublicBytes(public_key.getData(), public_key.getSize());
            if (pubKey1 == NULL) {
              // std::cout <<flag_str<<"error creat"<<std::endl;
              MS_LOG(ERROR) << "create pubKey1 success\n";
            }
            // int s_len1 = 32; //todo: defination the size of secret.
            unsigned char secret1[SECRET_MAX_LEN] = {0};
            unsigned char salt[SECRET_MAX_LEN] = {0};
            KeyAgreement::ComputeSharedKey(privKey1, pubKey1, SECRET_MAX_LEN, salt, SECRET_MAX_LEN, secret1);

            char secret_printf[1000] = {0};
            MS_LOG(INFO) << "fl_id : " << fl_id << "other id : " << *p_key;

            MS_LOG(INFO) << "secret sk: ";
            for (int i = 0; i < SECRET_MAX_LEN; i++) {
              sprintf(secret_printf, "%.2x ", secret1[i]);
            }
            MS_LOG(INFO) << "secret sk: " << std::string(secret_printf);

            std::vector<float> noise_tmp;
            Random::RandomAESCTR(&noise_tmp, noise_length, (const unsigned char *)secret1, SECRET_MAX_LEN);
            bool symbol_noise = getSymbol(fl_id, *p_key);
            size_t index = 0;
            size_t size_noise = noise_tmp.size();
            if (symbol_noise == false) {
              for (; index < size_noise; index++) {
                noise_tmp[index] = noise_tmp[index] * -1;
                noise[index] += noise_tmp[index];
              }
            } else {
              for (; index < size_noise; index++) {
                noise[index] += noise_tmp[index];
              }
            }
          }
        }
        client_keys_[fl_id] = noise;
        MS_LOG(INFO) << " fl_id : " << fl_id;
        for (size_t i = 0; i < noise.size(); i++) {
          MS_LOG(INFO) << " index : " << i << " noise_suv: " << noise[i];
        }
      } else {
        std::vector<float> noise;
        Random::RandomAESCTR(&noise, noise_length, (const unsigned char *)secret, SECRET_MAX_LEN);
        client_keys_[fl_id] = noise;
        MS_LOG(INFO) << " fl_id : " << fl_id;
        for (size_t i = 0; i < noise.size(); i++) {
          MS_LOG(INFO) << " index : " << i << " noise_bu: " << noise[i];
        }
      }
    }
  }

  std::unique_lock<std::mutex> lck(mtx_);
  keys_ready_ = true;
  cv_.notify_all();

  return true;
}

// about reconstruct secrets
bool CipherMgr::ReconstructSecrets(const int cur_iterator, std::string next_req_time,
                                   const SendReconstructSecret *reconstruct_secret_req,
                                   std::shared_ptr<FBBuilder> reconstruct_secret_resp_builder,
                                   const std::vector<std::string> &client_list) {
  if (reconstruct_secret_req == nullptr || reconstruct_secret_resp_builder == nullptr) {
    MS_LOG(ERROR) << "Request is nullptr or Response builder is nullptr. ";
    std::string reason = "Request is nullptr or Response builder is nullptr.";
    BuildReconstructSecretsRsp(reconstruct_secret_resp_builder, ResponseCode_RequestError, reason, cur_iterator,
                               next_req_time);
    return false;
  }
  if (!isGoodRequest_reconstructsecrets()) {
    MS_LOG(ERROR) << "Reconstruct secrets' clients number is invalid.";
    std::string reason = "number is invalid.";
    BuildReconstructSecretsRsp(reconstruct_secret_resp_builder, ResponseCode_RequestError, reason, cur_iterator,
                               next_req_time);
    return false;
  }

  // size_t cur_clients_num = count_client_num_;
  int iterator = reconstruct_secret_req->iteration();
  std::unique_lock<std::mutex> lock(restruct_mutex_);
  if (iterator == cur_iterator) {
    if (count_client_num_ < reconstruct_clients_num_need_) {
      // Gets the members of the deserialized data ： reconstruct_secret_req
      std::string fl_id_des = reconstruct_secret_req->fl_id()->str();
      if (find(clients_reconstruct_.begin(), clients_reconstruct_.end(), fl_id_des) ==
          clients_reconstruct_.end()) {  // not match fl_id_des, push new item into clients_reconstruct_
        clients_reconstruct_.push_back(fl_id_des);
        count_client_num_ = count_client_num_ + 1;
      } else {
        BuildReconstructSecretsRsp(reconstruct_secret_resp_builder, ResponseCode_RepeatRequest,
                                   "Client has sended messages.", cur_iterator, next_req_time);
        MS_LOG(INFO) << "Error, client has sended messages.";
        return true;
      }

      auto reconstruct_secret_shares = reconstruct_secret_req->reconstruct_secret_shares();
      int secret_shares_size = reconstruct_secret_shares->size();

      // add secret to map: reconstruct_secret_list_
      for (int i = 0; i < secret_shares_size; ++i) {
        auto cur_client_share = reconstruct_secret_shares->Get(i);
        std::string fl_id_src = cur_client_share->fl_id()->str();
        auto fbs_share = cur_client_share->share();
        size_t share_len = fbs_share->size();
        int index = cur_client_share->index();

        StringNew<unsigned char> share;
        CreateArray<unsigned char>(&share, share_len, fbs_share);
        clientshare_str value;
        value.fl_id = fl_id_des;
        value.share = share;
        value.index = index;
        if (reconstruct_secret_list_.find(fl_id_src) ==
            reconstruct_secret_list_.end()) {  // fl_id_des is not in reconstruct_secret_list_
          std::vector<clientshare_str> value_list;
          value_list.push_back(value);
          reconstruct_secret_list_.insert(std::pair<std::string, std::vector<clientshare_str>>(fl_id_src, value_list));
        } else  // fl_id_des is in reconstruct_secret_list_
          reconstruct_secret_list_[fl_id_src].push_back(value);
      }

      if (count_client_num_ == reconstruct_clients_num_need_) {
        ReconstructSecretsGenNoise(client_list);
        BuildReconstructSecretsRsp(reconstruct_secret_resp_builder, ResponseCode_SUCCEED,
                                   "Success,the secret will be reconstructed.", cur_iterator, next_req_time);
        MS_LOG(INFO) << "Success,the secret will be reconstructed.";
      } else {
        BuildReconstructSecretsRsp(reconstruct_secret_resp_builder, ResponseCode_SucNotReady,
                                   "Success,but the server is not ready to reconstruct secret yet.", cur_iterator,
                                   next_req_time);
        MS_LOG(INFO) << "Success,but the server is not ready to reconstruct secret yet.cur client num"
                     << count_client_num_;
      }

      return true;
    } else {
      BuildReconstructSecretsRsp(reconstruct_secret_resp_builder, ResponseCode_OutOfTime, "Clients' number is full.",
                                 cur_iterator, next_req_time);
      MS_LOG(INFO) << "Success,the secret will be reconstructed.";
      return true;
    }
    lock.unlock();
  } else {
    BuildReconstructSecretsRsp(reconstruct_secret_resp_builder, ResponseCode_OutOfTime,
                               "The iteration round of the client does not match the current iteration.", cur_iterator,
                               next_req_time);
    MS_LOG(ERROR) << "The iteration round of the client does not match the current iteration.";
    return false;
  }
  return true;
}

void CipherMgr::BuildReconstructSecretsRsp(std::shared_ptr<FBBuilder> fbb, const ResponseCode retcode,
                                           const std::string &reason, const int iteration,
                                           const std::string &next_req_time) {
  auto fbs_reason = fbb->CreateString(reason);
  auto fbs_next_req_time = fbb->CreateString(next_req_time);
  ReconstructSecretBuilder rsp_reconstruct_secret_builder(*(fbb.get()));
  rsp_reconstruct_secret_builder.add_retcode(retcode);
  rsp_reconstruct_secret_builder.add_reason(fbs_reason);
  rsp_reconstruct_secret_builder.add_iteration(iteration);
  rsp_reconstruct_secret_builder.add_next_req_time(fbs_next_req_time);
  auto rsp_reconstruct_secret = rsp_reconstruct_secret_builder.Finish();
  fbb->Finish(rsp_reconstruct_secret);
  return;
}

size_t CipherMgr::getReconstructSecretsNum() { return count_client_num_; }

void CipherMgr::clearReconstructSecrets() {
  std::unique_lock<std::mutex> lock_1(restruct_mutex_);
  if (count_client_num_ != 0) count_client_num_ = 0;
  if (reconstruct_secret_list_.size() != 0) reconstruct_secret_list_.clear();
  if (client_keys_.size() != 0) client_keys_.clear();
  if (shares_.size() != 0) {
    for (size_t i = 0; i < shares_.size(); i++) {
      if (shares_[i] != nullptr) {
        for (size_t i = 0; i < shares_.size(); i++) {
          if (shares_[i]->data != nullptr) {
            delete[](shares_[i]->data);
            shares_[i]->data = NULL;
          }
        }
        delete shares_[i];
        shares_[i] = nullptr;
      }
    }
  }
  if (clients_reconstruct_.size() != 0) {
    clients_reconstruct_.clear();
  }
  lock_1.unlock();

  std::unique_lock<std::mutex> lock_2(client_mutex_);
  clients_sharesecrets_.clear();
  lock_2.unlock();
}

}  // namespace mindarmour
}  // namespace mindspore
