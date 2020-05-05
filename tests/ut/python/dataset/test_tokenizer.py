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
# ==============================================================================
"""
Testing UnicodeCharTokenizer op in DE
"""
import mindspore.dataset as ds
from mindspore import log as logger
import mindspore.dataset.text as nlp
import numpy as np

DATA_FILE = "../../data/dataset/testTokenizerData/1.txt"
DATA_FILE2 = "../../data/dataset/testTokenizerData/2.txt"
NORMALIZE_FILE = "../../data/dataset/testTokenizerData/normalize.txt"
REGEX_REPLACE_FILE = "../../data/dataset/testTokenizerData/regex_replace.txt"
REGEX_TOKENIZER_FILE = "../../data/dataset/testTokenizerData/regex_tokenizer.txt"
BASIC_TOKENIZER_FILE = "../../data/dataset/testTokenizerData/basic_tokenizer.txt"


def split_by_unicode_char(input_strs):
    """
    Split utf-8 strings to unicode characters
    """
    out = []
    for s in input_strs:
        out.append([c for c in s])
    return out


def test_unicode_char_tokenizer():
    """
    Test UnicodeCharTokenizer
    """
    input_strs = ("Welcome to Beijing!", "北京欢迎您！", "我喜欢English!", "  ")
    dataset = ds.TextFileDataset(DATA_FILE, shuffle=False)
    tokenizer = nlp.UnicodeCharTokenizer()
    dataset = dataset.map(operations=tokenizer)
    tokens = []
    for i in dataset.create_dict_iterator():
        text = nlp.to_str(i['text']).tolist()
        tokens.append(text)
    logger.info("The out tokens is : {}".format(tokens))
    assert split_by_unicode_char(input_strs) == tokens


def test_whitespace_tokenizer():
    """
    Test WhitespaceTokenizer
    """
    whitespace_strs = [["Welcome", "to", "Beijing!"],
                       ["北京欢迎您！"],
                       ["我喜欢English!"],
                       [""]]
    dataset = ds.TextFileDataset(DATA_FILE, shuffle=False)
    tokenizer = nlp.WhitespaceTokenizer()
    dataset = dataset.map(operations=tokenizer)
    tokens = []
    for i in dataset.create_dict_iterator():
        text = nlp.to_str(i['text']).tolist()
        tokens.append(text)
    logger.info("The out tokens is : {}".format(tokens))
    assert whitespace_strs == tokens


def test_unicode_script_tokenizer():
    """
    Test UnicodeScriptTokenizer when para keep_whitespace=False
    """
    unicode_script_strs = [["Welcome", "to", "Beijing", "!"],
                           ["北京欢迎您", "！"],
                           ["我喜欢", "English", "!"],
                           [""]]
    dataset = ds.TextFileDataset(DATA_FILE, shuffle=False)
    tokenizer = nlp.UnicodeScriptTokenizer(keep_whitespace=False)
    dataset = dataset.map(operations=tokenizer)

    tokens = []
    for i in dataset.create_dict_iterator():
        text = nlp.to_str(i['text']).tolist()
        tokens.append(text)
    logger.info("The out tokens is : {}".format(tokens))
    assert unicode_script_strs == tokens


def test_unicode_script_tokenizer2():
    """
    Test UnicodeScriptTokenizer when para keep_whitespace=True
    """
    unicode_script_strs2 = [["Welcome", " ",  "to", " ", "Beijing", "!"],
                            ["北京欢迎您", "！"],
                            ["我喜欢", "English", "!"],
                            ["  "]]
    dataset = ds.TextFileDataset(DATA_FILE, shuffle=False)
    tokenizer = nlp.UnicodeScriptTokenizer(keep_whitespace=True)
    dataset = dataset.map(operations=tokenizer)
    tokens = []
    for i in dataset.create_dict_iterator():
        text = nlp.to_str(i['text']).tolist()
        tokens.append(text)
    print("The out tokens is :", tokens)
    assert unicode_script_strs2 == tokens


def test_case_fold():
    """
    Test CaseFold
    """
    expect_strs = ["welcome to beijing!", "北京欢迎您!", "我喜欢english!", "  "]
    dataset = ds.TextFileDataset(DATA_FILE, shuffle=False)
    op = nlp.CaseFold()
    dataset = dataset.map(operations=op)

    lower_strs = []
    for i in dataset.create_dict_iterator():
        text = nlp.to_str(i['text']).tolist()
        lower_strs.append(text)
    assert lower_strs == expect_strs


def test_normalize_utf8():
    """
    Test NormalizeUTF8
    """
    def normalize(normalize_form):
        dataset = ds.TextFileDataset(NORMALIZE_FILE, shuffle=False)
        normalize = nlp.NormalizeUTF8(normalize_form=normalize_form)
        dataset = dataset.map(operations=normalize)
        out_bytes = []
        out_texts = []
        for i in dataset.create_dict_iterator():
            out_bytes.append(i['text'])
            out_texts.append(nlp.to_str(i['text']).tolist())
        print("The out bytes is : ", out_bytes)
        print("The out texts is: ", out_texts)
        return out_bytes
    expect_normlize_data = [
        # NFC
        [b'\xe1\xb9\xa9', b'\xe1\xb8\x8d\xcc\x87', b'q\xcc\xa3\xcc\x87',
         b'\xef\xac\x81', b'2\xe2\x81\xb5', b'\xe1\xba\x9b\xcc\xa3'],
        # NFKC  
        [b'\xe1\xb9\xa9', b'\xe1\xb8\x8d\xcc\x87', b'q\xcc\xa3\xcc\x87',
         b'fi', b'25', b'\xe1\xb9\xa9'],
        # NFD 
        [b's\xcc\xa3\xcc\x87', b'd\xcc\xa3\xcc\x87', b'q\xcc\xa3\xcc\x87',
         b'\xef\xac\x81', b'2\xe2\x81\xb5', b'\xc5\xbf\xcc\xa3\xcc\x87'],    
        # NFKD 
        [b's\xcc\xa3\xcc\x87', b'd\xcc\xa3\xcc\x87', b'q\xcc\xa3\xcc\x87',
         b'fi', b'25', b's\xcc\xa3\xcc\x87']
    ]    
    assert normalize(nlp.utils.NormalizeForm.NFC) == expect_normlize_data[0]
    assert normalize(nlp.utils.NormalizeForm.NFKC) == expect_normlize_data[1]
    assert normalize(nlp.utils.NormalizeForm.NFD) == expect_normlize_data[2]
    assert normalize(nlp.utils.NormalizeForm.NFKD) == expect_normlize_data[3]


def test_regex_replace():
    """
    Test RegexReplace
    """
    def regex_replace(first, last, expect_str, pattern, replace):
        dataset = ds.TextFileDataset(REGEX_REPLACE_FILE, shuffle=False)
        if first > 1:
            dataset = dataset.skip(first - 1)
        if last >= first:
            dataset = dataset.take(last - first + 1)
        replace_op = nlp.RegexReplace(pattern, replace)
        dataset = dataset.map(operations=replace_op)
        out_text = []
        for i in dataset.create_dict_iterator():
            text = nlp.to_str(i['text']).tolist()
            out_text.append(text)
        print("Out:", out_text)   
        print("Exp:", expect_str)
        assert expect_str == out_text
    regex_replace(1, 2, ['H____ W____', "L__'_ G_"], "\\p{Ll}", '_')
    regex_replace(3, 5, ['hello', 'world', '31:beijing'], "^(\\d:|b:)", "")
    regex_replace(6, 6, ["WelcometoChina!"], "\\s+", "")
    regex_replace(7, 8, ['我不想长大', 'WelcometoShenzhen!'], "\\p{Cc}|\\p{Cf}|\\s+", "")


def test_regex_tokenizer():
    """
    Test RegexTokenizer
    """
    def regex_tokenizer(first, last, expect_str, delim_pattern, keep_delim_pattern):
        dataset = ds.TextFileDataset(REGEX_TOKENIZER_FILE, shuffle=False)
        if first > 1:
            dataset = dataset.skip(first - 1)
        if last >= first:
            dataset = dataset.take(last - first + 1)
        tokenizer_op = nlp.RegexTokenizer(delim_pattern, keep_delim_pattern)
        dataset = dataset.map(operations=tokenizer_op)
        out_text = []
        for i in dataset.create_dict_iterator():
            text = nlp.to_str(i['text']).tolist()
            out_text.append(text)
        print("Out:", out_text)   
        print("Exp:", expect_str)
        assert expect_str == out_text
    regex_tokenizer(1, 1, [['Welcome', 'to', 'Shenzhen!']], "\\s+", "")
    regex_tokenizer(1, 1, [['Welcome', ' ', 'to', ' ', 'Shenzhen!']], "\\s+", "\\s+")
    regex_tokenizer(2, 2, [['で', 'は', '４日']], r"\p{Hiragana}", r"\p{Hiragana}")
    regex_tokenizer(3, 3, [['hello', '!', '(:$)', 'there']], r"[\p{S}|\p{P}]+|\s", r"[\p{S}|\p{P}]+")
    regex_tokenizer(4, 4, [['hello', '12345', 'there']], r"\p{N}+", r"\p{N}+")
    regex_tokenizer(5, 5, [['show', 'me', 'some', '$', '100', 'bills', 'yo!']], r"\s|\p{S}", r"\p{S}")

                           
def test_basic_tokenizer():
    """
    Test BasicTokenizer
    """
    def _utf8(x):
        return x.encode('utf-8')
    def basic_tokenizer(first, last, expect_str, lower_case=False, keep_whitespace=False,
                        normalization_form=nlp.utils.NormalizeForm.NONE, preserve_unused_token=False):
        dataset = ds.TextFileDataset(BASIC_TOKENIZER_FILE, shuffle=False)
        if first > 1:
            dataset = dataset.skip(first - 1)
        if last >= first:
            dataset = dataset.take(last - first + 1)

        basic_tokenizer = nlp.BasicTokenizer(lower_case=lower_case, 
            keep_whitespace=keep_whitespace,
            normalization_form=normalization_form,
            preserve_unused_token=preserve_unused_token)                    

        dataset = dataset.map(operations=basic_tokenizer)
        count = 0
        for i in dataset.create_dict_iterator():
            np.testing.assert_array_equal(i['text'], expect_str[count])
            count = count + 1

    expected_tokens=np.array([[b'taste', b'the', b'rustisc', b'indiefrost'],
                           [
                               b'Han', b'Kuo', b'-', b'yu', b'(',
                               b'\xe9\x9f\x93', b'\xe5\x9c\x8b',
                               b'\xe9\xa3\x9f', b')', b'\xf0\x9f\xa4\x94'
                           ],
                           [
                               b'A\xc3\xb1ade', b'la', b'informaci\xc3\xb3n',
                               b'del', b'formulario', b'y', b'tus', b'preguntas'
                           ]])
    basic_tokenizer(1, 3 , expected_tokens)
    expected_tokens=np.array([[b'unwanted', b',', b'running'],
                              [b'anade', b'la', b'informacion', b'del', b'formulario', b'y', b'tus', b'preguntas']])
    basic_tokenizer(4, 5, expected_tokens, lower_case=True)

    expected_tokens= np.array([[
        b'An\xcc\x83ade', b'la', b'informacio\xcc\x81n', b'del',
        b'formulario', b'y', b'tus', b'preguntas'
    ]]) 
    basic_tokenizer(5, 5, expected_tokens, normalization_form=nlp.utils.NormalizeForm.NFD)

    expected_tokens=np.array([
        [_utf8(u'香'),
        _utf8(u'港'),
        _utf8(u'では４'),
        _utf8(u'日')],
        [
            _utf8(u'영어독해'),
            _utf8(u'자만심'),
            _utf8(u'왜'),
            _utf8(u'문제일까'),
        ],
        [
            _utf8(u'據'),
            _utf8(u'港'),
            _utf8(u'媒'),
            _utf8(u'《'),
            _utf8(u'東'),
            _utf8(u'網'),
            _utf8(u'》'),
            _utf8(u'報'),
            _utf8(u'導')
        ],
    ])        
    basic_tokenizer(6, 8, expected_tokens)
    expected_tokens=np.array([
        [_utf8(u'のテキストとして')],
    ])
    basic_tokenizer(9, 9, expected_tokens)

if __name__ == '__main__':
    test_unicode_char_tokenizer()
    test_whitespace_tokenizer()
    test_unicode_script_tokenizer()
    test_unicode_script_tokenizer2()
    test_case_fold()
    test_normalize_utf8()
    test_regex_replace()
    test_regex_tokenizer()
    test_basic_tokenizer()
    