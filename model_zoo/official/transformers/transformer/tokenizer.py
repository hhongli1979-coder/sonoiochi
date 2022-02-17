# from transformers import BertTokenizer
from collections import Counter


class Tokenzier:
    def __init__(self, vocab=None):
        if not vocab:
            self.vocab = Counter()

    def tokenize(self, sentence):
        return sentence.split()

    def convert_token_to_ids(self, sentence):
        # TODO: unk for the 0
        return [self.vocab.get(item, 0) for item in sentence]

    def build_vocab(self, data):
        for line in data:
            if line.strip():
                words = line.split()
                self.vocab.update(words)

        k, count = zip(*self.vocab.most_common())
        self.special_vocab = ['UNK', 'PAD', 'EOT']
        self.vocab = {k: (i+len(self.special_vocab)) for i, k in enumerate(k)}
        for i, w in enumerate(self.special_vocab):
            self.vocab[w] = i

# tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
