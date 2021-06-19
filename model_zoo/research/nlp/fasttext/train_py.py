import os
import torch.nn as nn
import torch.nn.functional as F
import torch
import torchtext
from torch.utils.tensorboard import SummaryWriter
import spacy
import random
import pandas
from torchtext import data


class FastText(nn.Module):
    def __init__(self, vocab_size, embedding_dim, output_dim, pad_idx):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)

        self.fc = nn.Linear(embedding_dim, output_dim)

    def forward(self, text):
        # text = [sent len, batch size]

        embedded = self.embedding(text)

        # embedded = [sent len, batch size, emb dim]

        embedded = embedded.permute(1, 0, 2)

        # embedded = [batch size, sent len, emb dim]

        pooled = F.avg_pool2d(embedded, (embedded.shape[1], 1)).squeeze(1)

        # pooled = [batch size, embedding_dim]

        return self.fc(pooled)


def init():
    print(os.path.abspath("."))
    df = pandas.read_csv('/home/wyw/wywbak/zhouen/All_Data/AG_News/train.csv', sep=',', header=None)
    df.columns = ['label', 'head', 'text']
    df.to_csv('train.tsv', sep='\t', index=False)


def generate_bigrams(x):
    n_grams = set(zip(*[x[i:] for i in range(2)]))
    for n_gram in n_grams:
        x.append(' '.join(n_gram))
    return x


def binary_accuracy(preds, y):
    """
    Returns accuracy per batch, i.e. if you get 8/10 right, this returns 0.8, NOT 8
    """

    # round predictions to the closest integer
    # rounded_preds = torch.round(torch.softmax(preds, dim=1))
    rounded_preds = preds.max(1)[1]
    correct = (rounded_preds == y).float()  # convert into float for division
    acc = correct.sum() / len(correct)
    return acc


def train(model, iterator, optimizer, criterion):
    epoch_loss = 0
    epoch_acc = 0

    model.train()

    for batch in iterator:
        optimizer.zero_grad()

        predictions = model(batch.text).squeeze(1)

        loss = criterion(predictions, batch.label)

        acc = binary_accuracy(predictions, batch.label)

        loss.backward()

        optimizer.step()

        epoch_loss += loss.item()
        epoch_acc += acc.item()

    return epoch_loss / len(iterator), epoch_acc / len(iterator)


def evaluate(model, iterator, criterion):
    epoch_loss = 0
    epoch_acc = 0

    model.eval()

    with torch.no_grad():
        for batch in iterator:
            predictions = model(batch.text).squeeze(1)

            loss = criterion(predictions, batch.label)

            acc = binary_accuracy(predictions, batch.label)

            epoch_loss += loss.item()
            epoch_acc += acc.item()

    return epoch_loss / len(iterator), epoch_acc / len(iterator)


import time


def epoch_time(start_time, end_time):
    elapsed_time = end_time - start_time
    elapsed_mins = int(elapsed_time / 60)
    elapsed_secs = int(elapsed_time - (elapsed_mins * 60))
    return elapsed_mins, elapsed_secs


if __name__ == '__main__':
    writer = SummaryWriter('./Result')
    SEED = 1234

    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    # init()
    TEXT = data.Field(tokenize='spacy', preprocessing=generate_bigrams)
    LABEL = data.LabelField(dtype=torch.long)
    fields = [
        ('label', LABEL),
        ('head', None),  # ignore age column
        ('text', TEXT)
    ]
    train_ds, test_data = data.TabularDataset.splits(
        path='/home/wyw/th/fatstext_code/',
        train='train.tsv',
        test='test.tsv',
        format='tsv',
        fields=fields,
        skip_header=True
    )
    train_data, valid_data = train_ds.split(random_state=random.seed(SEED))
    MAX_VOCAB_SIZE = 25000
    TEXT.build_vocab(train_data,
                     max_size=MAX_VOCAB_SIZE)

    LABEL.build_vocab(train_data)
    BATCH_SIZE = 64

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_iterator, test_iterator = data.BucketIterator.splits(
        (train_data, test_data),
        batch_size=BATCH_SIZE,
        sort_within_batch=True,
        sort_key=lambda x: len(x.text),
        device=device)
    # print(next(test_iterator))
    INPUT_DIM = len(TEXT.vocab)
    EMBEDDING_DIM = 100
    OUTPUT_DIM = 4
    PAD_IDX = TEXT.vocab.stoi[TEXT.pad_token]

    model = FastText(INPUT_DIM, EMBEDDING_DIM, OUTPUT_DIM, PAD_IDX)

    UNK_IDX = TEXT.vocab.stoi[TEXT.unk_token]

    model.embedding.weight.data[UNK_IDX] = torch.zeros(EMBEDDING_DIM)
    model.embedding.weight.data[PAD_IDX] = torch.zeros(EMBEDDING_DIM)

    import torch.optim as optim

    optimizer = optim.Adam(model.parameters())
    criterion = nn.CrossEntropyLoss()

    model = model.to(device)
    criterion = criterion.to(device)
    N_EPOCHS = 10

    best_valid_loss = float('inf')

    for epoch in range(N_EPOCHS):

        start_time = time.time()

        train_loss, train_acc = train(model, train_iterator, optimizer, criterion)
        test_loss, test_acc = evaluate(model, test_iterator, criterion)

        end_time = time.time()

        epoch_mins, epoch_secs = epoch_time(start_time, end_time)

        if test_loss < best_valid_loss:
            best_valid_loss = test_loss
            torch.save(model.state_dict(), 'tut3-model.pt')
        # writer.add_scalars('loss', {'train_loss': train_loss, 'test_loss': test_loss}, epoch)
        writer.add_scalar('ACC', test_acc * 100, epoch)
        writer.add_scalar('train_loss', train_loss, epoch)
        writer.add_scalar('test_loss', test_loss, epoch)
        print(f'Epoch: {epoch + 1:02} | Epoch Time: {epoch_mins}m {epoch_secs}s')
        print(f'\tTrain Loss: {train_loss:.3f} | Train Acc: {train_acc * 100:.2f}%')
        print(f'\t Val. Loss: {test_loss:.3f} |  Val. Acc: {test_acc * 100:.2f}%')
    print('ok')
'''
1," #39;Something Happened Fast #39; in Crashes","Flight recorders from two planes that crashed just three minutes apart Tuesday night are providing few clues to investigators but indicate  quot;something happened very fast, quot; a Kremlin representative said Thursday."

'''

