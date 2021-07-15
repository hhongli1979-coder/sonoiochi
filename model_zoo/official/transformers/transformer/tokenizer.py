# from transformers import BertTokenizer
from collections import Counter


class Tokenzier:
    def __init__(self, vocab=None):
        if not vocab:
            self.vocab = Counter()

    def tokenize(self, sentence):
        return sentence.split()

    def convert_token_to_ids(self, sentence):

        return [self.vocab[item] for item in sentence]

    def build_vocab(self, data):
        for line in data:
            if line.strip():
                words = line.split()
                self.vocab.update(words)

        k = self.vocab.most_common()
        self.vocab = {k: i for i, k in enumerate(k)}

# tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
