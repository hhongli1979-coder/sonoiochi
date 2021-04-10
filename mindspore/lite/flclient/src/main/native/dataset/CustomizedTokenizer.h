//
// Created by meng on 3/30/21.
//

#ifndef FEDERALLEARNING_MINDSPORE_LITE_FLCLIENT_SRC_MAIN_NATIVE_DATASET_CUSTOMIZEDTOKENIZER_H_
#define FEDERALLEARNING_MINDSPORE_LITE_FLCLIENT_SRC_MAIN_NATIVE_DATASET_CUSTOMIZEDTOKENIZER_H_
#include <fstream>
#include <iostream>
#include <cstdio>
#include <vector>
#include <map>
#include <ctime>
//#include <cstring>
//#include <algorithm>
//#include <cstdlib>
using namespace std;
#define MAX_SEQ_LENGTH 32
#define BATCH_SIZE 16
class CustomizedTokenizer
{
 public:
  CustomizedTokenizer();
  ~CustomizedTokenizer();

  void init(const std::string &vocab_file, bool do_lower_case);
  void initFromVocab(string vocab_array[], int vocab_size,bool do_lower_case);
  void tokenize(const string &text, string output_tokens[MAX_SEQ_LENGTH], int &seq_length);
  void tokenize(const string &text, int input_ids[MAX_SEQ_LENGTH],
                int attention_mask[MAX_SEQ_LENGTH], int token_type_ids[MAX_SEQ_LENGTH], int &seq_length);

//private:
  string _text;
  string _tokens[MAX_SEQ_LENGTH];
  int _tokens_length = 0;
  int _text_length = 0;

  map<string, int> _vocab;
  bool _do_lower_case = true;
  int _max_input_chars_per_word = 100;

  static void _lower_token(const string &token, string &new_token);
  void _split_text();
  void _clean_text();
  void _fixed_matching(int &pos, string &token);
  void _load_vocabFromVocab(string vocab_file[],int vocab_size);
  void _load_vocab(const string &vocab_file);
};



#endif  // FEDERALLEARNING_MINDSPORE_LITE_FLCLIENT_SRC_MAIN_NATIVE_DATASET_CUSTOMIZEDTOKENIZER_H_
