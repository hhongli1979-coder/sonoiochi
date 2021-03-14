# Copyright 2021 Huawei Technologies Co., Ltd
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
# ============================================================================
"""utils for data process"""
import re
from urllib.parse import unquote
import logging
import unicodedata
import json
import string


logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
                    datefmt='%m/%d/%Y %H:%M:%S',
                    level=logging.INFO)
logger = logging.getLogger(__name__)


class Example(object):
    """A single example of data"""
    def __init__(self,
                 qas_id,
                 path,
                 unique_id,
                 question_tokens,
                 doc_tokens,
                 sent_names,
                 sup_fact_id,
                 sup_para_id,
                 para_start_end_position,
                 sent_start_end_position,
                 question_text,
                 title_start_end_position=None):
        """init function"""
        self.qas_id = qas_id
        self.path = path
        self.unique_id = unique_id
        self.question_tokens = question_tokens
        self.doc_tokens = doc_tokens
        self.question_text = question_text
        self.sent_names = sent_names
        self.sup_fact_id = sup_fact_id
        self.sup_para_id = sup_para_id
        self.para_start_end_position = para_start_end_position
        self.sent_start_end_position = sent_start_end_position
        self.title_start_end_position = title_start_end_position


class InputFeatures(object):
    """A single set of features of data."""

    def __init__(self,
                 unique_id,
                 qas_id,
                 path,
                 sent_names,
                 doc_tokens,
                 doc_input_ids,
                 doc_input_mask,
                 doc_segment_ids,
                 query_tokens,
                 query_input_ids,
                 query_input_mask,
                 query_segment_ids,
                 para_spans,
                 sent_spans,
                 token_to_orig_map):
        """init function"""
        self.qas_id = qas_id
        self.doc_tokens = doc_tokens
        self.doc_input_ids = doc_input_ids
        self.doc_input_mask = doc_input_mask
        self.doc_segment_ids = doc_segment_ids
        self.path = path
        self.unique_id = unique_id
        self.sent_names = sent_names

        self.query_tokens = query_tokens
        self.query_input_ids = query_input_ids
        self.query_input_mask = query_input_mask
        self.query_segment_ids = query_segment_ids

        self.para_spans = para_spans
        self.sent_spans = sent_spans

        self.token_to_orig_map = token_to_orig_map


def whitespace_tokenize(text):
    """Runs basic whitespace cleaning and splitting on a piece of text."""
    text = text.strip()
    if not text:
        return []
    tokens = text.split()
    return tokens


def find_hyper_linked_titles(text_w_links):
    """find hyperlinked titles"""
    titles = re.findall(r'href=[\'"]?([^\'" >]+)', text_w_links)
    titles = [unquote(title) for title in titles]
    titles = [title[0].capitalize() + title[1:] for title in titles]
    return titles


def normalize_title(text):
    """Resolve different type of unicode encodings / capitarization in HotpotQA data."""
    text = unicodedata.normalize('NFD', text)
    return text[0].capitalize() + text[1:]


def normalize_text(text):
    """Resolve different type of unicode encodings / capitarization in HotpotQA data."""
    text = unicodedata.normalize('NFD', text)
    return text


def make_wiki_id(title, para_index):
    """make wiki id"""
    title_id = "{0}_{1}".format(normalize_title(title), para_index)
    return title_id


def convert_char_to_token_offset(orig_text, start_offset, end_offset, char_to_word_offset, doc_tokens):
    """build characters' offset"""
    length = len(orig_text)
    assert start_offset + length == end_offset
    assert end_offset <= len(char_to_word_offset)

    start_position = char_to_word_offset[start_offset]
    end_position = char_to_word_offset[start_offset + length - 1]

    actual_text = " ".join(
        doc_tokens[start_position:(end_position + 1)])

    assert actual_text.lower().find(orig_text.lower()) != -1
    return start_position, end_position


def _is_whitespace(c):
    """check whitespace"""
    if c == " " or c == "\t" or c == "\r" or c == "\n" or ord(c) == 0x202F:
        return True
    return False


def convert_text_to_tokens(context_text, return_word_start=False):
    """convert text to tokens"""
    doc_tokens = []
    char_to_word_offset = []
    words_start_idx = []
    prev_is_whitespace = True

    for idx, c in enumerate(context_text):
        if _is_whitespace(c):
            prev_is_whitespace = True
        else:
            if prev_is_whitespace:
                doc_tokens.append(c)
                words_start_idx.append(idx)
            else:
                doc_tokens[-1] += c
            prev_is_whitespace = False
        char_to_word_offset.append(len(doc_tokens) - 1)

    if not return_word_start:
        return doc_tokens, char_to_word_offset
    else:
        assert len(words_start_idx) == len(doc_tokens)
        return doc_tokens, char_to_word_offset, words_start_idx


def read_json(eval_file_name):
    """reader json files"""
    print("loading examples from {0}".format(eval_file_name))
    with open(eval_file_name) as reader:
        lines = json.load(reader)
    return lines


def write_json(data, out_file_name):
    """write json files"""
    print("writing {0} examples to {1}".format(len(data), out_file_name))
    with open(out_file_name, 'w') as writer:
        json.dump(data, writer, indent=4)


def get_edges(sentence):
    """get edges"""
    EDGE_XY = re.compile(r'<a href="(?!http|<a)(.*?)">(.*?)<\/a>')
    # ret = EDGE_XY.findall(sentence)
    ret = EDGE_XY.findall(sentence)
    return [(unquote(x), y) for x, y in ret]


def relocate_tok_span(orig_to_tok_index, orig_to_tok_back_index, word_tokens, subword_tokens,
                      orig_start_position, orig_end_position, orig_text, tokenizer, tok_to_orig_index=None):
    """relocate tokens' span"""
    if orig_start_position is None:
        return 0, 0

    tok_start_position = orig_to_tok_index[orig_start_position]
    if tok_start_position >= len(subword_tokens):
        return 0, 0

    if orig_end_position < len(word_tokens) - 1:
        tok_end_position = orig_to_tok_back_index[orig_end_position]
        if tok_to_orig_index and tok_to_orig_index[tok_end_position + 1] == -1:
            assert tok_end_position <= orig_to_tok_index[orig_end_position + 1] - 2
        else:
            assert tok_end_position == orig_to_tok_index[orig_end_position + 1] - 1
    else:
        tok_end_position = orig_to_tok_back_index[orig_end_position]
    return _improve_answer_span(
        subword_tokens, tok_start_position, tok_end_position, tokenizer, orig_text)


def generate_mapping(length, positions):
    """generate mapping"""
    start_mapping = [0] * length
    end_mapping = [0] * length
    for idx, (start, end) in enumerate(positions):
        start_mapping[start] = 1
        end_mapping[end] = 1
    return start_mapping, end_mapping


def _improve_answer_span(doc_tokens, input_start, input_end, tokenizer, orig_answer_text):
    """Returns tokenized answer spans that better match the annotated answer."""
    if tokenizer.__class__.__name__ in [
        "RobertaTokenizer",
        "LongformerTokenizer",
        "BartTokenizer",
        "RobertaTokenizerFast",
        "LongformerTokenizerFast",
        "BartTokenizerFast",
    ]:
        tok_answer_text = " ".join(tokenizer.tokenize(orig_answer_text, add_prefix_space=True))
    else:
        tok_answer_text = ' '.join(tokenizer.tokenize(orig_answer_text))

    for new_start in range(input_start, input_end + 1):
        for new_end in range(input_end, new_start - 1, -1):
            text_span = " ".join(doc_tokens[new_start: (new_end + 1)])
            if text_span == tok_answer_text:
                return new_start, new_end

    return input_start, input_end


def _largest_valid_index(spans, limit):
    """return largest valid index"""
    for idx in range(len(spans)):
        if spans[idx][1] >= limit:
            return idx
    return len(spans)


def remove_punc(text):
    """remove punctuation"""
    if text == " ":
        return ''
    exclude = set(string.punctuation)
    return ''.join(ch for ch in text if ch not in exclude)


def check_text_include_ans(ans, text):
    """check whether text include answer"""
    if normalize_answer(ans) in normalize_answer(text):
        return True
    return False


def remove_articles(text):
    """remove articles"""
    return re.sub(r'\b(a|an|the)\b', ' ', text)


def white_space_fix(text):
    """fix whitespace"""
    return ' '.join(text.split())


def lower(text):
    """lower text"""
    return text.lower()


def normalize_answer(s):
    """Lower text and remove punctuation, articles and extra whitespace."""
    return white_space_fix(remove_articles(remove_punc(lower(s))))

