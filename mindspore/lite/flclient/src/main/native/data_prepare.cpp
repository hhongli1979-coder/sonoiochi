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
#define MAX_SEQ_LENGTH 256

class CustomizedTokenizer
{
 public:
  CustomizedTokenizer();
  ~CustomizedTokenizer();

  void init(const string &vocab_file, bool do_lower_case);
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
  void _load_vocab(const string &vocab_file);
};

CustomizedTokenizer::CustomizedTokenizer() = default;

CustomizedTokenizer::~CustomizedTokenizer() {
  _vocab.clear();
}

void CustomizedTokenizer::init(const string &vocab_file, bool do_lower_case) {
  _do_lower_case = do_lower_case;
  _load_vocab(vocab_file);
}

void CustomizedTokenizer::tokenize(const string &text, string output_tokens[MAX_SEQ_LENGTH], int &seq_length) {
//  clock_t startTime;
//  double time_cost = 0.0;
  _text = text;
  _split_text();

  int output_tokens_pos = 0;

//  startTime = clock();
  for (int i = 0; i < _tokens_length; ++i) {
    int length = _tokens[i].length();
    if (length > _max_input_chars_per_word) {
      output_tokens[output_tokens_pos] = "[UNK]";
      output_tokens_pos++;
      if (MAX_SEQ_LENGTH <= output_tokens_pos) {
        _tokens_length = 0;
        output_tokens[MAX_SEQ_LENGTH - 1] = "[SEP]";
        return;
      }
      continue;
    }

    bool is_bad = false;
    int start = 0;
    vector<string> sub_tokens;
    while (start < length) {
      int end = length;
      string cur_substr;
      while (start < end) {
        string substr = _tokens[i].substr(start, end - start);
        if (start > 0) {
          substr.insert(0,"##");
        }
        if (_vocab.find(substr) != _vocab.end()) {
          cur_substr = substr;
          break;
        }
        end--;
      }
      if (cur_substr.empty()) {
        is_bad = true;
        break;
      }
      sub_tokens.emplace_back(cur_substr);
      start = end;
    }
    if (is_bad) {
      output_tokens[output_tokens_pos] = "[UNK]";
      output_tokens_pos++;
      if (MAX_SEQ_LENGTH <= output_tokens_pos) {
        _tokens_length = 0;
        output_tokens[MAX_SEQ_LENGTH - 1] = "[SEP]";
        return;
      }
    } else {
      for (const string& sub_token: sub_tokens) {
        output_tokens[output_tokens_pos] = sub_token;
        output_tokens_pos++;
        if (MAX_SEQ_LENGTH <= output_tokens_pos) {
          _tokens_length = 0;
          output_tokens[MAX_SEQ_LENGTH - 1] = "[SEP]";
          return;
        }
      }
    }
  }

  output_tokens[output_tokens_pos] = "[SEP]";
  for (int i = output_tokens_pos + 1; i < MAX_SEQ_LENGTH; ++i) {
    output_tokens[i] = "[PAD]";
  }
//  time_cost += (double)(clock() - startTime) / CLOCKS_PER_SEC;
  _tokens_length = 0;

//  cout << "Local run time is: " << time_cost << endl;
}

void CustomizedTokenizer::tokenize(const string &text, int input_ids[MAX_SEQ_LENGTH],
                                   int attention_mask[MAX_SEQ_LENGTH], int token_type_ids[MAX_SEQ_LENGTH],
                                   int &seq_length) {
//  clock_t startTime;
//  double time_cost = 0.0;
  _text = text;
  _split_text();

  int output_tokens_pos = 0;

//  startTime = clock();
  for (int i = 0; i < _tokens_length; ++i) {
    int length = _tokens[i].length();
    if (length > _max_input_chars_per_word) {
      input_ids[output_tokens_pos] = _vocab["[UNK]"];
      attention_mask[output_tokens_pos] = 1;
      token_type_ids[output_tokens_pos] = 0;
      output_tokens_pos++;
      if (MAX_SEQ_LENGTH <= output_tokens_pos) {
        _tokens_length = 0;
        input_ids[MAX_SEQ_LENGTH - 1] = _vocab["[SEP]"];
        attention_mask[MAX_SEQ_LENGTH - 1] = 1;
        token_type_ids[MAX_SEQ_LENGTH - 1] = 0;
        return;
      }
      continue;
    }

    bool is_bad = false;
    int start = 0;
    vector<string> sub_tokens;
    while (start < length) {
      int end = length;
      string cur_substr;
      while (start < end) {
        string substr = _tokens[i].substr(start, end - start);
        if (start > 0) {
          substr.insert(0,"##");
        }
        if (_vocab.find(substr) != _vocab.end()) {
          cur_substr = substr;
          break;
        }
        end--;
      }
      if (cur_substr.empty()) {
        is_bad = true;
        break;
      }
      sub_tokens.emplace_back(cur_substr);
      start = end;
    }
    if (is_bad) {
      input_ids[output_tokens_pos] = _vocab["[UNK]"];
      attention_mask[output_tokens_pos] = 1;
      token_type_ids[output_tokens_pos] = 0;
      output_tokens_pos++;
      if (MAX_SEQ_LENGTH <= output_tokens_pos) {
        _tokens_length = 0;
        input_ids[MAX_SEQ_LENGTH - 1] = _vocab["[SEP]"];
        attention_mask[MAX_SEQ_LENGTH - 1] = 1;
        token_type_ids[MAX_SEQ_LENGTH - 1] = 0;
        return;
      }
    } else {
      for (const string& sub_token: sub_tokens) {
        input_ids[output_tokens_pos] = _vocab[sub_token];
        attention_mask[output_tokens_pos] = 1;
        token_type_ids[output_tokens_pos] = 0;
        output_tokens_pos++;
        if (MAX_SEQ_LENGTH <= output_tokens_pos) {
          _tokens_length = 0;
          input_ids[MAX_SEQ_LENGTH - 1] = _vocab["[SEP]"];
          attention_mask[MAX_SEQ_LENGTH - 1] = 1;
          token_type_ids[MAX_SEQ_LENGTH - 1] = 0;
          return;
        }
      }
    }
  }
//  time_cost += (double)(clock() - startTime) / CLOCKS_PER_SEC;
  input_ids[output_tokens_pos] = _vocab["[SEP]"];
  attention_mask[output_tokens_pos] = 1;
  token_type_ids[output_tokens_pos] = 0;
  for (int i = output_tokens_pos + 1; i < MAX_SEQ_LENGTH; ++i) {
    input_ids[i] = 0;
    attention_mask[i] = 0;
    token_type_ids[i] = 0;
  }
  _tokens_length = 0;

//  cout << "Local run time is: " << time_cost << endl;
}

void CustomizedTokenizer::_lower_token(const string &token, string &new_token) {
  int length = token.length();
  if (token[0] == '[') {
    if (length == 5) {
      if (token[4] == ']') {
        if (token[1] == 'U' && token[2] == 'N' && token[3] == 'K') {
          new_token = token;
          return;
        }
        if (token[1] == 'S' && token[2] == 'E' && token[3] == 'P') {
          new_token = token;
          return;
        }
        if (token[1] == 'P' && token[2] == 'A' && token[3] == 'D') {
          new_token = token;
          return;
        }
        if (token[1] == 'C' && token[2] == 'L' && token[3] == 'S') {
          new_token = token;
          return;
        }
      }
    }
    if (length == 6) {
      if (token[1] == 'M' && token[2] == 'A' && token[3] == 'S' && token[4] == 'K' && token[5] == ']') {
        new_token = token;
        return;
      }
    }
  }

  for (char ch: token) {
    if (ch <= 90 && ch >= 65) {
      new_token += char(ch + 32);
    } else {
      new_token += ch;
    }
  }
}

void CustomizedTokenizer::_clean_text() {
  int pos;
  pos = _text.find("\u00A0");
  while (pos > 0) {
    _text = _text.replace(pos, 2, " ");
    pos = _text.find("\u00A0");
  }
  pos = _text.find("\u2800");
  while (pos > 0) {
    _text = _text.replace(pos, 3, " ");
    pos = _text.find("\u2800");
  }
  pos = _text.find("\u3000");
  while (pos > 0) {
    _text = _text.replace(pos, 3, " ");
    pos = _text.find("\u3000");
  }
  pos = _text.find("\ufeff");
  while (pos > 0) {
    _text = _text.replace(pos, 3, "");
    pos = _text.find("\ufeff");
  }
  pos = _text.find("\ue312");
  while (pos > 0) {
    _text = _text.replace(pos, 3, "");
    pos = _text.find("\ue312");
  }
}

void CustomizedTokenizer::_load_vocab(const string &vocab_file) {
  int index = 0;
  fstream fin;
  fin.open(vocab_file, ios::in);
  if (fin.is_open()) {
    string basicString;
    while (!fin.eof()) {
      getline(fin, basicString, '\n');
      if (!basicString.empty()) {
        _vocab[basicString] = index;
      }
      index++;
    }
    fin.close();
  }
}

void CustomizedTokenizer::_fixed_matching(int &pos, string &token) {
  token += _text[pos];
  int rest_length = _text_length - pos;
  if (rest_length < 2) {
    pos++;
    return;
  }
  if (_text[pos] == char(-16)) {
    if (rest_length < 4) {
      pos++;
      return;
    }
    if (_text[pos+1] < char(0) && _text[pos+2] < char(0) && _text[pos+3] < char(0)) {
      token += _text[pos+1];
      token += _text[pos+2];
      token += _text[pos+3];
      pos += 4;
      return;
    }
    pos++;
    return;
  }
  if (_text[pos] >= char(-62) && _text[pos] <= char(-37)) {
    if (_text[pos+1] < char(0)) {
      token += _text[pos+1];
      pos += 2;
      return;
    }
    pos++;
    return;
  }
  if (rest_length < 3) {
    pos++;
    return;
  }
  if (_text[pos+1] < char(0) && _text[pos+2] < char(0)) {
    token += _text[pos+1];
    token += _text[pos+2];
    pos += 3;
    return;
  }
  pos++;
}

void CustomizedTokenizer::_split_text() {
  // Performs invalid character removal and whitespace cleanup on text.
  _clean_text();
  _text_length = _text.length();
  int pos = 0;
  string token;
  _tokens[_tokens_length++] = "[CLS]";
  while (pos < _text_length) {
    if (_tokens_length == MAX_SEQ_LENGTH) {
      break;
    }
    if (_text[pos] == ' ') {
      if (!token.empty()) {
        if (token[0] >= char(0) && _do_lower_case) {
          string new_token;
          _lower_token(token, new_token);
          _tokens[_tokens_length++] = new_token;
        } else {
          _tokens[_tokens_length++] = token;
        }
        token.clear();
      }
      pos++;
      continue;
    }
    // We treat all non-letter/number ASCII as punctuation.
    // Characters such as "^", "$", and "`" are not in the Unicode
    // Punctuation class but we treat them as punctuation anyways, for
    // consistency.
    if ((_text[pos] >= char(33) && _text[pos] <= char(47)) ||
      (_text[pos] >= char(58) && _text[pos] <= char(64)) ||
      (_text[pos] >= char(91) && _text[pos] <= char(96)) ||
      (_text[pos] >= char(123) && _text[pos] <= char(126))
      ) {
      if (!token.empty()) {
        if (token[0] >= char(0) && _do_lower_case) {
          string new_token;
          _lower_token(token, new_token);
          _tokens[_tokens_length++] = new_token;
        } else {
          _tokens[_tokens_length++] = token;
        }
        token.clear();
      }
      if (_text[pos] == char(91)) {
        if (pos < _text_length - 4) {
          if (_text[pos+1] == 'S' && _text[pos+2] == 'E' && _text[pos+3] == 'P' && _text[pos+4] == ']') {
            _tokens[_tokens_length++] = "[SEP]";
            pos += 5;
            continue;
          }
          if (_text[pos+1] == 'U' && _text[pos+2] == 'N' && _text[pos+3] == 'K' && _text[pos+4] == ']') {
            _tokens[_tokens_length++] = "[UNK]";
            pos += 5;
            continue;
          }
          if (_text[pos+1] == 'P' && _text[pos+2] == 'A' && _text[pos+3] == 'D' && _text[pos+4] == ']') {
            _tokens[_tokens_length++] = "[PAD]";
            pos += 5;
            continue;
          }
          if (_text[pos+1] == 'C' && _text[pos+2] == 'L' && _text[pos+3] == 'S' && _text[pos+4] == ']') {
            _tokens[_tokens_length++] = "[CLS]";
            pos += 5;
            continue;
          }
        }
        if (pos < _text_length - 5) {
          if (_text[pos+1] == 'M' && _text[pos+2] == 'A' && _text[pos+3] == 'S' && _text[pos+4] == 'K' &&
            _text[pos+5] == ']') {
            _tokens[_tokens_length++] = "[MASK]";
            pos += 6;
            continue;
          }
        }
      }
      string temp = {_text[pos]};
      _tokens[_tokens_length++] = temp;
      pos++;
      continue;
    }
    if (_text[pos] < char(0)) {
      if (!token.empty()) {
        if (token[0] >= char(0) && _do_lower_case) {
          string new_token;
          _lower_token(token, new_token);
          _tokens[_tokens_length++] = new_token;
        } else {
          _tokens[_tokens_length++] = token;
        }
        token.clear();
      }
      _fixed_matching(pos, token);
      _tokens[_tokens_length++] = token;
      token.clear();
    } else {
      token += _text[pos];
      pos++;
    }
  }
  if (!token.empty()) {
    if (token[0] >= char(0) && _do_lower_case) {
      string new_token;
      _lower_token(token, new_token);
      _tokens[_tokens_length++] = new_token;
    } else {
      _tokens[_tokens_length++] = token;
    }
  }
}

int main()
{
  cout << "-----------" << endl;
  string vocab_file = "/home/lizheng/tcwu/model_save/nlp/albert_chinese_tiny/vocab.txt";
  bool do_lower_case = true;
  CustomizedTokenizer customized_tokenizer;
  customized_tokenizer.init(vocab_file, do_lower_case);
  clock_t startTime = clock();

  string text = "";
  string tokens[MAX_SEQ_LENGTH];
  int input_ids[MAX_SEQ_LENGTH];
  int attention_mask[MAX_SEQ_LENGTH];
  int token_type_ids[MAX_SEQ_LENGTH];
  int seq_length;
  for (int i = 0; i < 10000; ++i) {
    customized_tokenizer.tokenize(text, input_ids, attention_mask, token_type_ids, seq_length);
//    for (int input_id : input_ids) {
//      cout << input_id << ' ';
//    }
//    cout << endl;
//    for (int j : attention_mask) {
//      cout << j << ' ';
//    }
//    cout << endl;
//    for (int token_type_id : token_type_ids) {
//      cout << token_type_id << ' ';
//    }
//    cout << endl;

    if (i == 1)
      break;
  }
  cout << "The run time is: " << (double)(clock() - startTime) / CLOCKS_PER_SEC << endl;
  cout << "-----------" << endl;
  return 0;
}
