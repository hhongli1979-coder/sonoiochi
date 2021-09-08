# Copyright 2020-2021 Huawei Technologies Co., Ltd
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
The module text.utils provides some general methods for NLP text processing.
For example, you can use Vocab to build a dictionary,
use to_bytes and to_str to encode and decode strings into a specified format.
"""
from enum import IntEnum

import os
import mindspore
import mindspore._c_dataengine as cde
import numpy as np

from .validators import check_from_file, check_from_list, check_from_dict, check_from_dataset, \
    check_from_dataset_sentencepiece, check_from_file_sentencepiece, check_save_model

__all__ = [
    "Vocab", "SentencePieceVocab", "to_str", "to_bytes", "Vectors", "Glove"
]


class Vocab(cde.Vocab):
    """
    Vocab object that is used to lookup a word.

    It contains a map that maps each word(str) to an id (int).
    """

    @classmethod
    @check_from_dataset
    def from_dataset(cls, dataset, columns=None, freq_range=None, top_k=None, special_tokens=None, special_first=True):
        """
        Build a vocab from a dataset.

        This would collect all unique words in a dataset and return a vocab within
        the frequency range specified by user in freq_range. User would be warned if no words fall into the frequency.
        Words in vocab are ordered from highest frequency to lowest frequency. Words with the same frequency would be
        ordered lexicographically.

        Args:
            dataset(Dataset): dataset to build vocab from.
            columns(list[str], optional): column names to get words from. It can be a list of column names.
                (default=None, where all columns will be used. If any column isn't string type, will return error).
            freq_range(tuple, optional): A tuple of integers (min_frequency, max_frequency). Words within the frequency
                range would be kept. 0 <= min_frequency <= max_frequency <= total_words. min_frequency=0 is the same as
                min_frequency=1. max_frequency > total_words is the same as max_frequency = total_words.
                min_frequency/max_frequency can be None, which corresponds to 0/total_words separately
                (default=None, all words are included).
            top_k(int, optional): top_k is greater than 0. Number of words to be built into vocab. top_k means most
                frequent words are taken. top_k is taken after freq_range. If not enough top_k, all words will be taken
                (default=None, all words are included).
            special_tokens(list, optional):  A list of strings, each one is a special token. For example
                special_tokens=["<pad>","<unk>"] (default=None, no special tokens will be added).
            special_first(bool, optional): Whether special_tokens will be prepended/appended to vocab. If special_tokens
                is specified and special_first is set to True, special_tokens will be prepended (default=True).

        Returns:
            Vocab, vocab built from the dataset.
        """
        return dataset.build_vocab(columns, freq_range, top_k, special_tokens, special_first)

    @classmethod
    @check_from_list
    def from_list(cls, word_list, special_tokens=None, special_first=True):
        """
        Build a vocab object from a list of word.

        Args:
            word_list(list): A list of string where each element is a word of type string.
            special_tokens(list, optional):  A list of strings, each one is a special token. for example
                special_tokens=["<pad>","<unk>"] (default=None, no special tokens will be added).
            special_first(bool, optional): Whether special_tokens is prepended or appended to vocab. If special_tokens
                is specified and special_first is set to True, special_tokens will be prepended (default=True).

        Returns:
            Vocab, vocab built from the `list`.
        """
        if special_tokens is None:
            special_tokens = []
        return super().from_list(word_list, special_tokens, special_first)

    @classmethod
    @check_from_file
    def from_file(cls, file_path, delimiter="", vocab_size=None, special_tokens=None, special_first=True):
        """
        Build a vocab object from a list of word.

        Args:
            file_path (str): Path to the file which contains the vocab list.
            delimiter (str, optional): A delimiter to break up each line in file, the first element is taken to be
                the word (default="").
            vocab_size (int, optional): Number of words to read from file_path (default=None, all words are taken).
            special_tokens (list, optional):  A list of strings, each one is a special token. for example
                special_tokens=["<pad>","<unk>"] (default=None, no special tokens will be added).
            special_first (bool, optional): Whether special_tokens will be prepended/appended to vocab,
                If special_tokens is specified and special_first is set to True,
                special_tokens will be prepended (default=True).

        Returns:
            Vocab, vocab built from the file.
        """
        if vocab_size is None:
            vocab_size = -1
        if special_tokens is None:
            special_tokens = []
        return super().from_file(file_path, delimiter, vocab_size, special_tokens, special_first)

    @classmethod
    @check_from_dict
    def from_dict(cls, word_dict):
        """
        Build a vocab object from a dict.

        Args:
            word_dict (dict): Dict contains word and id pairs, where word should be str and id be int. id is recommended
                to start from 0 and be continuous. ValueError will be raised if id is negative.

        Returns:
            Vocab, vocab built from the `dict`.
        """

        return super().from_dict(word_dict)


class SentencePieceVocab(cde.SentencePieceVocab):
    """
    SentencePiece object that is used to do words segmentation.
    """

    @classmethod
    @check_from_dataset_sentencepiece
    def from_dataset(cls, dataset, col_names, vocab_size, character_coverage, model_type, params):
        """
        Build a SentencePiece from a dataset.

        Args:
            dataset(Dataset): Dataset to build SentencePiece.
            col_names(list): The list of the col name.
            vocab_size(int): Vocabulary size.
            character_coverage(float): Amount of characters covered by the model, good defaults are: 0.9995 for
                languages with rich character set like Japanese or Chinese and 1.0 for other languages with small
                character set.
            model_type(SentencePieceModel): It can be any of [SentencePieceModel.UNIGRAM, SentencePieceModel.BPE,
                SentencePieceModel.CHAR, SentencePieceModel.WORD], default is SentencePieceModel.UNIGRAM. The input
                sentence must be pre-tokenized when using SentencePieceModel.WORD type.

                - SentencePieceModel.UNIGRAM, Unigram Language Model means the next word in the sentence is assumed to
                  be independent of the previous words generated by the model.
                - SentencePieceModel.BPE, refers to byte pair encoding algorithm, which replaces the most frequent pair
                  of bytes in a sentence with a single, unused byte.
                - SentencePieceModel.CHAR, refers to char based sentencePiece Model type.
                - SentencePieceModel.WORD, refers to word based sentencePiece Model type.

            params(dict): A dictionary with no incoming parameters.

        Returns:
            SentencePieceVocab, vocab built from the dataset.
        """

        return dataset.build_sentencepiece_vocab(col_names, vocab_size, character_coverage,
                                                 DE_C_INTER_SENTENCEPIECE_MODE[model_type], params)

    @classmethod
    @check_from_file_sentencepiece
    def from_file(cls, file_path, vocab_size, character_coverage, model_type, params):
        """
        Build a SentencePiece object from a list of word.

        Args:
            file_path(list): Path to the file which contains the SentencePiece list.
            vocab_size(int): Vocabulary size.
            character_coverage(float): Amount of characters covered by the model, good defaults are: 0.9995 for
                languages with rich character set like Japanese or Chinese and 1.0 for other languages with small
                character set.
            model_type(SentencePieceModel): It can be any of [SentencePieceModel.UNIGRAM, SentencePieceModel.BPE,
                SentencePieceModel.CHAR, SentencePieceModel.WORD], default is SentencePieceModel.UNIGRAM. The input
                sentence must be pre-tokenized when using SentencePieceModel.WORD type.

                - SentencePieceModel.UNIGRAM, Unigram Language Model means the next word in the sentence is assumed to
                  be independent of the previous words generated by the model.
                - SentencePieceModel.BPE, refers to byte pair encoding algorithm, which replaces the most frequent pair
                  of bytes in a sentence with a single, unused byte.
                - SentencePieceModel.CHAR, refers to char based sentencePiece Model type.
                - SentencePieceModel.WORD, refers to word based sentencePiece Model type.

            params(dict): A dictionary with no incoming parameters(The parameters are derived from SentencePiece
                library).

                .. code-block::

                    input_sentence_size 0
                    max_sentencepiece_length 16

        Returns:
            SentencePieceVocab, vocab built from the file.
        """
        return super().from_file(file_path, vocab_size, character_coverage,
                                 DE_C_INTER_SENTENCEPIECE_MODE[model_type], params)

    @classmethod
    @check_save_model
    def save_model(cls, vocab, path, filename):
        """
        Save model into given filepath.

        Args:
            vocab(SentencePieceVocab): A SentencePiece object.
            path(str): Path to store model.
            filename(str): The name of the file.
        """
        super().save_model(vocab, path, filename)


def to_str(array, encoding='utf8'):
    """
    Convert NumPy array of `bytes` to array of `str` by decoding each element based on charset `encoding`.

    Args:
        array (numpy.ndarray): Array of `bytes` type representing strings.
        encoding (str): Indicating the charset for decoding.

    Returns:
        numpy.ndarray, NumPy array of `str`.
    """

    if not isinstance(array, np.ndarray):
        raise TypeError('input should be a NumPy array.')

    return np.char.decode(array, encoding)


def to_bytes(array, encoding='utf8'):
    """
    Convert NumPy array of `str` to array of `bytes` by encoding each element based on charset `encoding`.

    Args:
        array (numpy.ndarray): Array of `str` type representing strings.
        encoding (str): Indicating the charset for encoding.

    Returns:
        numpy.ndarray, NumPy array of `bytes`.
    """

    if not isinstance(array, np.ndarray):
        raise ValueError('input should be a NumPy array.')

    return np.char.encode(array, encoding)


class JiebaMode(IntEnum):
    """
    An enumeration for JiebaTokenizer.

    Possible enumeration values are: JiebaMode.MIX, JiebaMode.MP, JiebaMode.HMM.

    - JiebaMode.MIX: tokenize with a mix of MPSegment and HMMSegment algorithm.
    - JiebaMode.MP: tokenize with MPSegment algorithm.
    - JiebaMode.HMM: tokenize with Hiddel Markov Model Segment algorithm.
    """
    MIX = 0
    MP = 1
    HMM = 2


class NormalizeForm(IntEnum):
    """
    An enumeration for NormalizeUTF8.

    Possible enumeration values are: NormalizeForm.NONE, NormalizeForm.NFC, NormalizeForm.NFKC, NormalizeForm.NFD,
    NormalizeForm.NFKD.

    - NormalizeForm.NONE: do nothing for input string tensor.
    - NormalizeForm.NFC: normalize with Normalization Form C.
    - NormalizeForm.NFKC: normalize with Normalization Form KC.
    - NormalizeForm.NFD: normalize with Normalization Form D.
    - NormalizeForm.NFKD: normalize with Normalization Form KD.
    """
    NONE = 0
    NFC = 1
    NFKC = 2
    NFD = 3
    NFKD = 4


class SentencePieceModel(IntEnum):
    """
    An enumeration for SentencePieceModel.

    Possible enumeration values are: SentencePieceModel.UNIGRAM, SentencePieceModel.BPE, SentencePieceModel.CHAR,
    SentencePieceModel.WORD.

    - SentencePieceModel,UNIGRAM: Unigram Language Model means the next word in the sentence is assumed to be
      independent of the previous words generated by the model.
    - SentencePieceModel.BPE: refers to byte pair encoding algorithm, which replaces the most frequent pair of bytes in
      a sentence with a single, unused byte.
    - SentencePieceModel.CHAR: refers to char based sentencePiece Model type.
    - SentencePieceModel.WORD: refers to word based sentencePiece Model type.
    """
    UNIGRAM = 0
    BPE = 1
    CHAR = 2
    WORD = 3


DE_C_INTER_SENTENCEPIECE_MODE = {
    SentencePieceModel.UNIGRAM: cde.SentencePieceModel.DE_SENTENCE_PIECE_UNIGRAM,
    SentencePieceModel.BPE: cde.SentencePieceModel.DE_SENTENCE_PIECE_BPE,
    SentencePieceModel.CHAR: cde.SentencePieceModel.DE_SENTENCE_PIECE_CHAR,
    SentencePieceModel.WORD: cde.SentencePieceModel.DE_SENTENCE_PIECE_WORD
}


class SPieceTokenizerOutType(IntEnum):
    """
    An enumeration for SPieceTokenizerOutType.

    Possible enumeration values are: SPieceTokenizerOutType.STRING, SPieceTokenizerOutType.INT.

    - SPieceTokenizerOutType.STRING: means output type of SentencePice Tokenizer is string.
    - SPieceTokenizerOutType.INT: means output type of SentencePice Tokenizer is int.
    """
    STRING = 0
    INT = 1


class SPieceTokenizerLoadType(IntEnum):
    """
    An enumeration for SPieceTokenizerLoadType.

    Possible enumeration values are: SPieceTokenizerLoadType.FILE, SPieceTokenizerLoadTypeMODEL.

    - SPieceTokenizerLoadType.FILE: Load sentencepiece tokenizer from local sentencepiece vocab file.
    - SPieceTokenizerLoadType.MODEL: Load sentencepiece tokenizer from sentencepiece vocab instance.
    """
    FILE = 0
    MODEL = 1


class Vectors(cde.VectorsOp):
    """
    Vectors object that is used to lookup tokens.

    It contains a map that maps each token(str)/tokens(list(str)) to a tensor(Tensor).
    Args:
        file_path(str): Word vector file path
        unknown_init(callable, optional):by default, initialize out-of-vocabulary word vectors to zero
             vectors; can be any function that takes in a Tensor and returns a Tensor of the same size (default=None)
        max_vectors(int, optional):this can be used to limit the number of pre-trained vectors loaded.
            Most pre-trained vector sets are sorted in the descending order of word frequency. Thus, in
            situations where the entire set doesn’t fit in memory, or is not needed for another reason,
            passing max_vectors can limit the size of the loaded set. (default=None)

    Examples:
        >>> import numpy as np
        >>>
        >>> trainpath = "../data/dataset/testVectors/train.txt"  #Pre-train word vectors needed
        >>> myUnk = Tensor(np.array([-1, -1, -1, -1, -1]))
        >>> myMaxVectors = 5
        >>> vector = text.Vectors(file_path=trainpath, unknown_init=myUnk, max_vectors=myMaxVectors)
    """

    def __init__(self, file_path, unknown_init=None, max_vectors=None):
        if not os.path.exists(file_path):
            print("Error:Sorry, the file does not exist.")
            raise FileNotFoundError("Sorry, the file does not exist.")
        if max_vectors is not None and max_vectors <= 0:
            print("Error:max_vectors cannot be less than or equal to zero.")
            raise ValueError("max_vectors cannot be less than or equal to zero.")

        if unknown_init is None:
            unknown_ = mindspore.Tensor([])
            flag = 0
        else:
            unknown_ = unknown_init
            flag = 1
        self.unknown_init = unknown_() if hasattr(unknown_, '__call__') else unknown_
        self.max_vectors = -1 if max_vectors is None else max_vectors
        self.tensor_dict = super().make_vector(file_path, self.max_vectors)
        self.dim = len(list(self.tensor_dict.values())[0])
        if flag == 1 and self.unknown_init.asnumpy().shape[0] != self.dim:
            print("Error:The count of `unknown_init`s element is different with word vector.")
            raise TypeError("The count of `unknown_init`s element is different with word vector.")

    def lookup(self, tokens, lower_case_backup=False):
        """
            Find the tensor corresponding to the token

            Args:
                tokens(str or list of str): Words or lists of words
                lower_case_backup(bool, optional): Whether to find the lowercase form of the word (default=False)

            Returns:
                tensor

            Examples:
                >>> import numpy as np
                >>>
                >>> trainpath = "../data/dataset/testVectors/train.txt"  #Pre-train word vectors needed
                >>> myUnk = Tensor(np.array([-1, -1, -1, -1, -1]))
                >>> myMaxVectors = 5
                >>> vector = text.Vectors(file_path=trainpath, unknown_init=myUnk, max_vectors=myMaxVectors)
                >>> testString = ['the', '.', 'that', 'of', 'am']  #set the testString according to Pre-train word vectors
                >>> print(vector.lookup(testString))
        """

        if not isinstance(tokens, list):
            if not isinstance(tokens, str):
                raise TypeError('tokens should be a str or a list(str)')
            if tokens is str:
                tokens = tokens.split()
            else:
                for i in tokens:
                    if not isinstance(i, str):
                        raise TypeError('tokens should be a str or a list(str)')

        if lower_case_backup:
            tokens = [token.lower() for token in tokens]
        array = super().lookup(self.tensor_dict, tokens, self.unknown_init.asnumpy(), self.dim)
        tensor = mindspore.Tensor(array).reshape(len(tokens), self.dim)
        return tensor

class Glove(Vectors):
    """
    Glove object that is used to lookup tokens in pre-train words set.

    It contains a map that maps each token(str)/tokens(list(str)) to a tensor(Tensor).
    Args:
        file_path(str): Word vector file path
        unknown_init(callable, optional):by default, initialize out-of-vocabulary word vectors to zero
             tensor; can be any function that takes in a Tensor and returns a Tensor of the same size (default=None)
        max_vectors(int, optional):this can be used to limit the number of pre-trained vectors loaded.
            Most pre-trained vector sets are sorted in the descending order of word frequency. Thus, in
            situations where the entire set doesnt fit in memory, or is not needed for another reason,
            passing max_vectors can limit the size of the loaded set. (default=None)

    Examples:
        >>> import numpy as np
        >>>
        >>> trainpath = "../data/dataset/testVectors/train.txt"  #Pre-train word vectors needed
        >>> myUnk = Tensor(np.array([-1, -1, -1, -1, -1]))
        >>> myMaxVectors = 5
        >>> glove = text.Glove(file_path=trainpath, unknown_init=myUnk, max_vectors=myMaxVectors)
    """
    def __init__(self, file_path, unknown_init=None, max_vectors=None):
        super(Glove, self).__init__(file_path, unknown_init=unknown_init,
                                       max_vectors=max_vectors)
                                       