# Copyright 2020 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
c transforms for all text related operators
"""

import os
import re

import mindspore._c_dataengine as cde

from .utils import JiebaMode, NormalizeForm
from .validators import check_lookup, check_jieba_add_dict, \
    check_jieba_add_word, check_jieba_init


class Lookup(cde.LookupOp):
    """
        Lookup operator that looks up a word to an id
    Args:
        vocab(Vocab): a Vocab object
        unknown(None,int): default id to lookup a word that is out of vocab
    """

    @check_lookup
    def __init__(self, vocab, unknown=None):
        if unknown is None:
            super().__init__(vocab)
        else:
            super().__init__(vocab, unknown)


DE_C_INTER_JIEBA_MODE = {
    JiebaMode.MIX: cde.JiebaMode.DE_JIEBA_MIX,
    JiebaMode.MP: cde.JiebaMode.DE_JIEBA_MP,
    JiebaMode.HMM: cde.JiebaMode.DE_JIEBA_HMM
}


class JiebaTokenizer(cde.JiebaTokenizerOp):
    """
    Tokenize Chinese string into words based on dictionary.

    Args:
        hmm_path (str): the dictionary file is used by  HMMSegment algorithm,
            the dictionary can be obtained on the official website of cppjieba.
        mp_path(str): the dictionary file is used by MPSegment algorithm,
            the dictionary can be obtained on the official website of cppjieba.
        mode (Enum):  [Default "MIX"], "MP" model will tokenize with MPSegment algorithm,
            "HMM" mode will tokenize with Hiddel Markov Model Segment algorithm,
            "MIX" model will tokenize with a mix of MPSegment and HMMSegment algorithm.
    """

    @check_jieba_init
    def __init__(self, hmm_path, mp_path, mode=JiebaMode.MIX):
        self.mode = mode
        self.__check_path__(hmm_path)
        self.__check_path__(mp_path)
        super().__init__(hmm_path, mp_path,
                         DE_C_INTER_JIEBA_MODE[mode])

    @check_jieba_add_word
    def add_word(self, word, freq=None):
        """
        Add user defined word to JiebaTokenizer's dictionary
        Args:
            word(required, string): The word to be added to the JiebaTokenizer instance.
                The added word will not be written into the built-in dictionary on disk.
            freq(optional, int): The frequency of the word to be added, The higher the frequency,
                the better change the word will be tokenized(default None, use default frequency).
        """
        if freq is None:
            super().add_word(word, 0)
        else:
            super().add_word(word, freq)

    @check_jieba_add_dict
    def add_dict(self, user_dict):
        """
        Add user defined word to JiebaTokenizer's dictionary
        Args:
            user_dict(path/dict):Dictionary to be added, file path or Python dictionary,
            Python Dict format: {word1:freq1, word2:freq2,...}
            Jieba dictionary format : word(required), freq(optional), such as:
                word1 freq1
                word2
                word3 freq3
        """
        if isinstance(user_dict, str):
            self.__add_dict_py_file(user_dict)
        elif isinstance(user_dict, dict):
            for k, v in user_dict.items():
                self.add_word(k, v)
        else:
            raise ValueError("the type of user_dict must str or dict")

    def __add_dict_py_file(self, file_path):
        """Add user defined word by file"""
        words_list = self.__parser_file(file_path)
        for data in words_list:
            if data[1] is None:
                freq = 0
            else:
                freq = int(data[1])
            self.add_word(data[0], freq)

    def __parser_file(self, file_path):
        """parser user defined word by file"""
        if not os.path.exists(file_path):
            raise ValueError(
                "user dict file {} is not exist".format(file_path))
        file_dict = open(file_path)
        data_re = re.compile('^(.+?)( [0-9]+)?$', re.U)
        words_list = []
        for item in file_dict:
            data = item.strip()
            if not isinstance(data, str):
                data = self.__decode(data)
            words = data_re.match(data).groups()
            if len(words) != 2:
                raise ValueError(
                    "user dict file {} format error".format(file_path))
            words_list.append(words)
        return words_list

    def __decode(self, data):
        """decode the dict file to utf8"""
        try:
            data = data.decode('utf-8')
        except UnicodeDecodeError:
            raise ValueError("user dict file must utf8")
        return data.lstrip('\ufeff')

    def __check_path__(self, model_path):
        """check model path"""
        if not os.path.exists(model_path):
            raise ValueError(
                " jieba mode file {} is not exist".format(model_path))


class UnicodeCharTokenizer(cde.UnicodeCharTokenizerOp):
    """
    Tokenize a scalar tensor of UTF-8 string to Unicode characters.
    """


class WhitespaceTokenizer(cde.WhitespaceTokenizerOp):
    """
    Tokenize a scalar tensor of UTF-8 string on ICU defined whitespaces(such as: ' ', '\t', '\r', '\n').
    """


class UnicodeScriptTokenizer(cde.UnicodeScriptTokenizerOp):
    """
    Tokenize a scalar tensor of UTF-8 string on Unicode script boundaries.

    Args:
        keep_whitespace(bool, optional): If or not emit whitespace tokens (default False)
    """

    def __init__(self, keep_whitespace=False):
        self.keep_whitespace = keep_whitespace
        super().__init__(self.keep_whitespace)


class CaseFold(cde.CaseFoldOp):
    """
    Applies case folding to every UTF8 string in the input.
    """


DE_C_INTER_NORMALIZE_FORM = {
    NormalizeForm.NONE: cde.NormalizeForm.DE_NORMALIZE_NONE,
    NormalizeForm.NFC: cde.NormalizeForm.DE_NORMALIZE_NFC,
    NormalizeForm.NFKC: cde.NormalizeForm.DE_NORMALIZE_NFKC,
    NormalizeForm.NFD: cde.NormalizeForm.DE_NORMALIZE_NFD,
    NormalizeForm.NFKD: cde.NormalizeForm.DE_NORMALIZE_NFKD
}

class NormalizeUTF8(cde.NormalizeUTF8Op):
    def __init__(self, normalize_form=NormalizeForm.NFKC):
        self.normalize_form = DE_C_INTER_NORMALIZE_FORM[normalize_form]
        super().__init__(self.normalize_form)


class RegexReplace(cde.RegexReplaceOp):
    """
    Replace input string element matching regex 'pattern' with 'rewrite'.
    Args:
        pattern(string): the pattern of regex.
        replace(string): the string to replace matched element.
        replace_all(bool): If false, only replace first matched element.
    """
    def __init__(self, pattern, replace, replace_all=True):
        self.pattern = pattern
        self.replace = replace
        self.replace_all = replace_all
        super().__init__(self.pattern, self.replace, self.replace_all)


class RegexTokenizer(cde.RegexTokenizerOp):
    """
    Split input scalar string by delimiters that match a regex pattern.
    Args:
        delim_regex_pattern(string): the pattern of regex delimiters.
        keep_delim_regex_pattern(string): the pattern of regex delimiters that should be kept in the output strings.
    """
    def __init__(self, delim_pattern, keep_delim=''):
        self.delim_pattern = delim_pattern
        self.keep_delim = keep_delim
        super().__init__(self.delim_pattern, self.keep_delim)


class BasicTokenizer(cde.BasicTokenizerOp):
    """
    Tokenize a scalar tensor of UTF-8 string by some deterministic rules.
    For most language, split by whitespace; for Chinese, Japanese, and Korean characters, split by Unicode characters.
    Args:
        lower_case(bool): If true, to lowercase the text, apply NFD normalization, and strip accents characters.
        keep_whitespace(bool): If or not emit whitespace tokens (default False)。
        normalization_form(NormalizeForm):  If not none and lower_case is False,
        the text will be normalized to 'normalization_form'.
        preserve_unused_token(bool): If true, text in the regex format "\\[unused\\d+\\]" will be treated as a token.
    """
    def __init__(self, lower_case=False, keep_whitespace=False, normalization_form=None, preserve_unused_token=False):
        self.lower_case = lower_case
        self.keep_whitespace = keep_whitespace
        self.normalization_form = DE_C_INTER_NORMALIZE_FORM[normalization_form] 
        self.preserve_unused_token = preserve_unused_token
        super().__init__(self.lower_case, self.keep_whitespace, self.normalization_form, self.preserve_unused_token)


class WordpieceTokenizer:
    """
    Tokenizes a tensor of UTF-8 string tokens into subword pieces.
    Args:
        lookup(Lookup): The lookup table of vacab.
        suffix_indicator: (optional) The characters prepended to a wordpiece to
            indicate that it is a suffix to another subword. Default is '##'.
        max_bytes_per_word: (optional) Max size of input token. Default is 100.
        max_chars_per_token: (optional) Max size of subwords, excluding suffix
            indicator. If known, providing this improves the efficiency of decoding long words.
        token_out_type: (optional) The type of the token to return. This can be
        `tf.int64` IDs, or `tf.string` subwords. The default is `tf.int64`.
        unknown_token: (optional) The value to use when an unknown token is found.
        Default is "[UNK]". If this is set to a string, and `token_out_type` is
        `tf.int64`, the `vocab_lookup_table` is used to convert the
        `unknown_token` to an integer. If this is set to `None`,
        out-of-vocabulary tokens are left as is.
        split_unknown_characters: (optional) Whether to split out single unknown
        characters as subtokens. If False (default), words containing unknown
        characters will be treated as single unknown tokens.

    """
    def __init__(self, lookup, suffix_indicator='##',
                 max_bytes_per_token=100,
                 max_chars_per_token=None,
                 token_out_type='int32',
                 unknown_token='<unk>',
                 split_unknown_token_characters=False):
        pass


# class BertTokenizer:
#     def __init__(self,
#                  vacab,
#                  suffix_indicator="##",
#                  max_bytes_per_word=100,
#                  token_type='int32',
#                  unknown_token='[UNK]',

#                  lower_case=False,
#                  keep_whitespace=False,
#                  normalization_form=None,
#                  preserve_unused_token=False
#                  split_unknown_characters=False,                 
#                  ):
#         pass

