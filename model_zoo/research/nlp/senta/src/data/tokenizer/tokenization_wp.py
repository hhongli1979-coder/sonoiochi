
from src.common.register import RegisterSet
from src.data.tokenizer.tokenizer import Tokenizer

from .tokenization_utils import BpeEncoder, convert_by_vocab


@RegisterSet.tokenizer.register
class GptBpeTokenizer(Tokenizer):
    """Gpt bpe tokenizer
    """
    def __init__(self, vocab_file, split_char=" ", unk_token="[UNK]", params=None):
        Tokenizer.__init__(self, vocab_file, split_char, unk_token, params=params)

        assert params.get("bpe_json_file", False), "params must have encoder_json_file"
        assert params.get("bpe_vocab_file", False), "params must have vocab_bpe_file"
        vocab_bpe_file = params.get("bpe_vocab_file", False)
        encoder_json_file = params.get("bpe_json_file", False)

        self.gptbpe_tokenizer = BpeEncoder(encoder_json_file, vocab_bpe_file)

    def tokenize(self, text):
        """
        tokenize
        """
        return [str(token) for token in self.gptbpe_tokenizer.encode(text)]

    def convert_tokens_to_ids(self, tokens):
        """
        convert_tokens_to_ids
        """
        return convert_by_vocab(self.vocabulary.vocab_dict, tokens)

    def convert_ids_to_tokens(self, ids):
        """
        convert_ids_to_tokens
        """
        return convert_by_vocab(self.vocabulary.id_dict, ids)


