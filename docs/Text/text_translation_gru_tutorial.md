# `MindSpore`语言翻译

本教程介绍了如何使用`MindSpore`预处理包含英语和德语句子的著名数据集Mutil30k，并使用它来训练序列到序列模型，并能将德语句子翻译成英语。


在本教程结束时，您将可以将句子预处理为张量以用于 NLP 建模，并通过`mindspore.dataset.MindDatasets`处理后的数据来训练和验证模型。
## 数据处理

`MindSpore`拥有的工具函数可以创建轻松迭代的数据集，以此创建语言翻译模型。 在此示例中，我们将展示如何对原始文本句子进行标记，构建词汇表以及将标记数字化为张量。

注意：本教程中的分词需要 `nltk` 我们使用 `NLTK` 是因为它为英语以外的其他语言的分词提供了强大的支持。 `nltk`提供了`english`标记器，并支持其他英语标记器（例如 `german`），所以对于语言翻译（需要多种语言），nltk 是您的最佳选择之一。

要运行本教程，请先使用`pip`或`conda`安装`nltk`。 接下来，下载英语和德语 nltk 分词器的原始数据：
```py
pip install nltk
import nltk
nltk.download()
```

本文采用了Mutil30k数据集作为示例数据集，所以要从WMT16官网下载数据集并用其来生成后缀为.tok文件和两个vocab文件，并将其分别命名为vocab.de和vocab.en方便辨识。

那么，首先引入处理数据所需环境



```python
# 引入环境变量
import os
import argparse
from collections import Counter
import nltk
# 如果download不行，手动安装
# nltk.data.find(".")
from nltk.tokenize import word_tokenize

```


### 创建标记句子文件方法
为了之后更好对于句子进行区分和翻译定位，我们需要对文本中需要标注的地方做好标注，所以为了解决这个问题，需要定义`create_tokenized_sentences`方法，根据该函数的用处需要两个参数：`input_files`为需要转换为标记句子的文件，`language`为需要转换的语言


```python

def create_tokenized_sentences(input_files, language):
    '''
    创建带有标记的句子文件
    '''
    sentence = []
    total_lines = open(input_files, "r").read().splitlines()
    # 逐句处理
    for line in total_lines:
        line = line.strip('\r\n ')
        line = line.lower()
        tokenize_sentence = word_tokenize(line, language)
        str_sentence = " ".join(tokenize_sentence)
        sentence.append(str_sentence)
    tokenize_file = input_files + ".tok"
    f = open(tokenize_file, "w")
    for line in sentence:
        f.write(line)
        f.write("\n")
    f.close()
```


### 创建定义词汇集合方法
当我们拥有带有标记文件后，需要为其创建该文本所对应的词汇表，定义`get_dataset_vocab`方法便是为了将语言语句文本生成一份词汇文本，该示例中定义了两个输入变量：`text_file`参数为所要转换的文本文件，`vocab_file`参数为文本对应的vocab文件


```python
def get_dataset_vocab(text_file, vocab_file):
    '''
    创建词汇表
    '''
    counter = Counter()
    text_lines = open(text_file, "r").read().splitlines()
    for line in text_lines:
        for word in line.strip('\r\n ').split(' '):
            if word:
                counter[word] += 1
    vocab = open(vocab_file, "w")
    basic_label = ["<unk>", "<pad>", "<sos>", "<eos>"]
    for label in basic_label:
        vocab.write(label + "\n")
    for key, f in sorted(counter.items(), key=lambda x: x[1], reverse=True):
        if f < 2:
            continue
        vocab.write(key + "\n")
    vocab.close()
```

###  定义合并数据集方法保留全部数据
Mutil30k数据集不存在全数据集合，集合如下图所示，为了数据安全和方便之后拆分数据所以最好保存全部数据作为两个新数据`all_de.tok`,`all_en.tok`。
```py
train.de
train.en
val.de
val.en
test.de
test.en
```


```python
def MergeText(root_dir, file_list, output_file):
    '''
    合并文本文件
    '''
    output_file = os.path.join(root_dir, output_file)
    f_output = open(output_file, "w")
    for file_name in file_list:
        text_path = os.path.join(root_dir, file_name) + ".tok"
        f = open(text_path)
        f_output.write(f.read() + "\n")
    f_output.close()
```

通过遍历将所需文件进行标记，合并`MergeText`来生成全部文本集并通过`get_dataset_vocab`来创建两个所需文件的词汇表


```python
dataset_path = "./nltk_predata"
src_file_list = ["train.de", "test.de", "val.de"]
dst_file_list = ["train.en", "test.en", "val.en"]
for file in src_file_list:
    file_path = os.path.join(dataset_path, file)
    create_tokenized_sentences(file_path, "english")
for file in dst_file_list:
    file_path = os.path.join(dataset_path, file)
    create_tokenized_sentences(file_path, "german")
src_all_file = "all.de.tok"
dst_all_file = "all.en.tok"
MergeText(dataset_path, src_file_list, src_all_file)
MergeText(dataset_path, dst_file_list, dst_all_file)
src_vocab = os.path.join(dataset_path, "vocab.de")
dst_vocab = os.path.join(dataset_path, "vocab.en")
get_dataset_vocab(os.path.join(dataset_path, src_all_file), src_vocab)
get_dataset_vocab(os.path.join(dataset_path, dst_all_file), dst_vocab)

```

### 引入所需环境
至此我们得到了所需的所有数据，现在我们开始讲解如何利用`MindSpore`将数据进行预处理和转换MindRecord格式数据。

首先我们先来引入我们后续所要用的环境变量


```python
import time
import ast
import collections
import logging
import numpy as np
import math
from mindspore import Tensor, Parameter
import sys
import unicodedata
from mindspore.mindrecord import FileWriter
from mindspore.context import ParallelMode
from mindspore import context
from mindspore.communication.management import init
from mindspore.train.callback import Callback, CheckpointConfig, ModelCheckpoint, TimeMonitor
from mindspore.train import Model
from mindspore.common import set_seed
from mindspore.train.loss_scale_manager import DynamicLossScaleManager
from mindspore.nn.optim import Adam
import mindspore.common.dtype as mstype
import mindspore.dataset as ds
import mindspore.dataset.transforms.c_transforms as deC

```

### 设置默认参数
在开始书写功能前，我们需要定义在运行环境下的一些默认参数，这些参数可以通过改变这些默认参数进行全局修改。
在该实验示例中，目前只支持`昇腾Ascend`作为计算核心


```python
set_seed(1)
parser = argparse.ArgumentParser(description="GRU training")
parser.add_argument("--num_splits", type=int, default=1,
                    help='The MindRecord file will be split into the number of partition.')
parser.add_argument("--clip_to_max_len", type=ast.literal_eval, default=False,
                    help='clip sequences to maximum sequence length.')
parser.add_argument("--max_seq_length", type=int, default=32, help='Maximum sequence length.')
parser.add_argument("--bucket", type=ast.literal_eval, default=[32],
                    help='bucket sequence length')
parser.add_argument("--dataset_path", type=str, default="", help="Dataset path")
parser.add_argument("--pre_trained", type=str, default=None, help="Pretrained file path.")
parser.add_argument("--device_id", type=int, default=0, help="Device id, default: 0.")
parser.add_argument('--ckpt_path', type=str, default='outputs/', help='Checkpoint save location. Default: outputs/')
parser.add_argument('--outputs_dir', type=str, default='./output_data', help='Checkpoint save location. Default: outputs/')
args = parser.parse_args(['--max_seq_length','32'])
# 选用Ascend方式计算
context.set_context(mode=context.GRAPH_MODE, device_target="Ascend", device_id=args.device_id, save_graphs=False)
```

### 创建转换可打印代码方法
将数据读进去前需要将文本转换为可被打印的代码，方便后续查看和控制。传入参数`text`为需要转换编码格式的文本文件



```python
def convert_to_printable(text):
    """
    将文本转换为可打印的代码格式
    """
    if sys.version_info[0] == 3:
        if isinstance(text, str):
            return text
        if isinstance(text, bytes):
            return text.decode("utf-8", "ignore")
        raise ValueError("Only support type `str` or `bytes`, while text type is `%s`" % (type(text)))
    raise ValueError("Only supported when running on Python3.")

```

### 创建转换unicode方法
将数据读进去前需要将文本转换为Unicode的代码。传入参数`text`为需要转换编码格式的文本文件



```python
def convert_to_unicode(text):
    """
    将文本转换为Unicode的代码格式
    """
    if sys.version_info[0] == 3:
        if isinstance(text, str):
            return text
        if isinstance(text, bytes):
            return text.decode("utf-8", "ignore")
        raise ValueError("Only support type `str` or `bytes`, while text type is `%s`" % (type(text)))
    if sys.version_info[0] == 2:
        if isinstance(text, str):
            return text.decode("utf-8", "ignore")
        if isinstance(text, unicode):
            return text
        raise ValueError("Only support type `str` or `unicode`, while text type is `%s`" % (type(text)))
    raise ValueError("Only supported when running on Python2 or Python3.")

```


### 将vocab文件读取并转换为字典
读取词汇文件并转换为`{token:id}`字典格式，传入参数`vocab_file`为vocab文件对象



```python
def load_vocab_file(vocab_file):
    vocab_dict = collections.OrderedDict()
    index = 0
    with open(vocab_file, "r") as vocab:
        while True:
            token = convert_to_unicode(vocab.readline())
            if not token:
                break
            token = token.strip()
            vocab_dict[token] = index
            index += 1
    return vocab_dict
```

### 定义vocab字典转换为序列
根据上面vocab转义后的`{token:id}`格式转换为`[tokens|ids]`格式，所以该函数需要传入两个参数`item`和`vocab_dict`，其中`vocab`为`load_vocab_file`中生成的vocab对象，
`item`为迭代的对象


```python
def convert_by_vocab_dict(vocab_dict, items):
    UNK = "<unk>"
    """
    Converts a sequence of [tokens|ids] according to the vocab dict.
    """
    output = []
    for item in items:
        if item in vocab_dict:
            output.append(vocab_dict[item])
        else:
            output.append(vocab_dict[UNK])
    return output
```


##  定义空格分割器类
因为文本特殊性，这里需要对文本进行自定义空格分类器。需要定义五个大的部分:`_is_whitespace_char`,`_is_control_char`,`_clean_text`,`_whitespace_tokenize`,`tokenize`。分别负责的功能如下： 

`_is_whitespace_char`：提供控制符判定为空格功能

`_is_control_char`：提供判断是否为控制符功能

`_clean_text`：提供清理无效字符并清理空格功能

`_whitespace_tokenize`：提供空格切分功能

`tokenize`：定义清理pipline


```python
class WhiteSpaceTokenizer():
    """
    Whitespace tokenizer.
    """
    def __init__(self, vocab_file):
        self.vocab_dict = load_vocab_file(vocab_file)
        self.inv_vocab_dict = {index: token for token, index in self.vocab_dict.items()}

    def _is_whitespace_char(self, char):
        """
        检查是否是空格(替换 "\t", "\n", "\r" 当做空格).
        """
        if char in (" ", "\t", "\n", "\r"):
            return True
        uni = unicodedata.category(char)
        if uni == "Zs":
            return True
        return False

    def _is_control_char(self, char):
        """
        检查是否为控制符
        """
        if char in ("\t", "\n", "\r"):
            return False
        uni = unicodedata.category(char)
        if uni in ("Cc", "Cf"):
            return True
        return False

    def _clean_text(self, text):
        """
        删除错误字符并删除多余空格
        """
        output = []
        for char in text:
            cp = ord(char)
            if cp == 0 or cp == 0xfffd or self._is_control_char(char):
                continue
            if self._is_whitespace_char(char):
                output.append(" ")
            else:
                output.append(char)
        return "".join(output)

    def _whitespace_tokenize(self, text):
        """
        按照空格切分字符并删除做操作的空格
        """
        text = text.strip()
        text = text.lower()
        if text.endswith("."):
            text = text.replace(".", " .")
        if not text:
            tokens = []
        else:
            tokens = text.split()
        return tokens

    def tokenize(self, text):
        """
        切分文本pipline
        """
        text = convert_to_unicode(text)
        text = self._clean_text(text)
        tokens = self._whitespace_tokenize(text)
        return tokens

    def convert_tokens_to_ids(self, tokens):
        return convert_by_vocab_dict(self.vocab_dict, tokens)

    def convert_ids_to_tokens(self, ids):
        return convert_by_vocab_dict(self.inv_vocab_dict, ids)

```

### 创建单个实例类
`WhiteSpaceTokenizer`让我们拥有了一个完整的数据切分器，现在需要通过定义一个方法来验证我们是否完成了上述功能的搭建，所以通过定义`SampleInstance`类来确认我们是否完成了上述功能。



```python
class SampleInstance():
    """单个句子对示例"""

    def __init__(self, source_tokens, target_tokens):
        self.source_tokens = source_tokens
        self.target_tokens = target_tokens

    def __str__(self):
        s = ""
        s += "source_tokens: %s\n" % (" ".join(
            [tokenization.convert_to_printable(x) for x in self.source_tokens]))
        s += "target tokens: %s\n" % (" ".join(
            [tokenization.convert_to_printable(x) for x in self.target_tokens]))
        s += "\n"
        return s

    def __repr__(self):
        return self.__str__()

```

### 定义训练实例方法和提取训练特征方法
现在可以通过定义一个`create_training_instance`方法来让`SampleInstance`类来创建一个训练的实例，该方法需要传递四个参数：

source_words:原始语言语句

target_words:翻译目标语言

max_seq_length:最大序列长度

clip_to_max_len:削减最大长度



```python
def create_training_instance(source_words, target_words, max_seq_length, clip_to_max_len):
    """为句子创建句子对示例."""
    EOS = "<eos>"
    SOS = "<sos>"

    if len(source_words) >= max_seq_length-1 or len(target_words) >= max_seq_length-1:
        if clip_to_max_len:
            source_words = source_words[:min([len(source_words, max_seq_length-2)])]
            target_words = target_words[:min([len(target_words, max_seq_length-2)])]
        else:
            return None
    source_tokens = [SOS] + source_words + [EOS]
    target_tokens = [SOS] + target_words + [EOS]
    instance = SampleInstance(
        source_tokens=source_tokens,
        target_tokens=target_tokens)
    return instance
def get_instance_features(instance, tokenizer_src, tokenizer_trg, max_seq_length, bucket):
    """从句子对中获取特征."""
    def _find_bucket_length(source_tokens, target_tokens):
        source_ids = tokenizer_src.convert_tokens_to_ids(source_tokens)
        target_ids = tokenizer_trg.convert_tokens_to_ids(target_tokens)
        num = max(len(source_ids), len(target_ids))
        assert num <= bucket[-1]
        for index in range(1, len(bucket)):
            if bucket[index - 1] < num <= bucket[index]:
                return bucket[index]
        return bucket[0]

    def _convert_ids_and_mask(tokenizer, input_tokens, seq_max_bucket_length):
        input_ids = tokenizer.convert_tokens_to_ids(input_tokens)
        input_mask = [1] * len(input_ids)
        assert len(input_ids) <= max_seq_length

        while len(input_ids) < seq_max_bucket_length:
            input_ids.append(1)
            input_mask.append(0)

        assert len(input_ids) == seq_max_bucket_length
        assert len(input_mask) == seq_max_bucket_length

        return input_ids, input_mask

    seq_max_bucket_length = _find_bucket_length(instance.source_tokens, instance.target_tokens)
    source_ids, source_mask = _convert_ids_and_mask(tokenizer_src, instance.source_tokens, seq_max_bucket_length)
    target_ids, target_mask = _convert_ids_and_mask(tokenizer_trg, instance.target_tokens, seq_max_bucket_length)

    features = collections.OrderedDict()
    features["source_ids"] = np.asarray(source_ids)
    features["source_mask"] = np.asarray(source_mask)
    features["target_ids"] = np.asarray(target_ids)
    features["target_mask"] = np.asarray(target_mask)

    return features, seq_max_bucket_length
```


现在来定义`get_instance_features`方法来提取实例语句中的特征，该方法需要提供如下参数：

instance: 实例对象

tokenizer_src/tokenizer_trg: 源/目的语言标记

max_seq_length: 最大序列长度

bucket：分块数


```python
def get_instance_features(instance, tokenizer_src, tokenizer_trg, max_seq_length, bucket):
    """获取实例特征"""
    def _find_bucket_length(source_tokens, target_tokens):
        source_ids = tokenizer_src.convert_tokens_to_ids(source_tokens)
        target_ids = tokenizer_trg.convert_tokens_to_ids(target_tokens)
        num = max(len(source_ids), len(target_ids))
        assert num <= bucket[-1]
        for index in range(1, len(bucket)):
            if bucket[index - 1] < num <= bucket[index]:
                return bucket[index]
        return bucket[0]
    # 转换ids和mask
    def _convert_ids_and_mask(tokenizer, input_tokens, seq_max_bucket_length):
        input_ids = tokenizer.convert_tokens_to_ids(input_tokens)
        input_mask = [1] * len(input_ids)
        assert len(input_ids) <= max_seq_length

        while len(input_ids) < seq_max_bucket_length:
            input_ids.append(1)
            input_mask.append(0)

        assert len(input_ids) == seq_max_bucket_length
        assert len(input_mask) == seq_max_bucket_length

        return input_ids, input_mask

    seq_max_bucket_length = _find_bucket_length(instance.source_tokens, instance.target_tokens)
    source_ids, source_mask = _convert_ids_and_mask(tokenizer_src, instance.source_tokens, seq_max_bucket_length)
    target_ids, target_mask = _convert_ids_and_mask(tokenizer_trg, instance.target_tokens, seq_max_bucket_length)

    features = collections.OrderedDict()
    features["source_ids"] = np.asarray(source_ids)
    features["source_mask"] = np.asarray(source_mask)
    features["target_ids"] = np.asarray(target_ids)
    features["target_mask"] = np.asarray(target_mask)

    return features, seq_max_bucket_length

```

## 配置路径文件并生产可转换数据
上述已经定义完毕所有处理文件所必须的函数，接下来我们导入所需处理的文件路径，路径参数如下：

input_file : 数据集路径

output_file: 保存mindrecord文件路径

src_file/trg_file: 源/目的语言对照词汇表


```python
input_file = "nltk_predata/"
output_file = "nltk_mindrecord/mindrecord"
src_file = "nltk_predata/vocab.de"
trg_file = "nltk_predata/vocab.en"
```

现在我们开始读取路径内容，提取数据特征并通过输出示例来确认输出样式，最后保存为MindRecord格式


```python
logging.basicConfig(level=logging.INFO)
# 读取标记文件
tokenizer_src = WhiteSpaceTokenizer(src_file)
tokenizer_trg = WhiteSpaceTokenizer(trg_file)
input_files = ["nltk_predata/train.de.tok","nltk_predata/train.en.tok"]
logging.info("*** Read from input files ***")
output_file = output_file
logging.info("*** Write to output files ***")
logging.info("  %s", output_file)
total_written = 0
total_read = 0
feature_dict = {}
for i in args.bucket:
    feature_dict[i] = []
for input_file in input_files:
    # 开始读取文件
    logging.info("*** Reading from   %s ***", input_file)
    with open(input_file, "r") as reader:
        while True:
            line = convert_to_unicode(reader.readline())
            if not line:
                break
            total_read += 1
            if total_read % 100000 == 0:
                logging.info("Read %d ...", total_read)
            if line.strip() == "":
                continue
            source_tokens = tokenizer_src.tokenize(line)
            target_tokens = tokenizer_trg.tokenize(line)
            # 判断是否满足最大序列要求
            if len(source_tokens) >= args.max_seq_length or len(target_tokens) >= args.max_seq_length:
                print(len(target_tokens), args.max_seq_length)
                logging.info("ignore long sentence!")
                continue
            instance = create_training_instance(source_tokens, target_tokens, args.max_seq_length,
                                                clip_to_max_len=args.clip_to_max_len)
            if instance is None:
                continue
            features, seq_max_bucket_length = get_instance_features(instance, tokenizer_src, tokenizer_trg,
                                                                    args.max_seq_length, args.bucket)
            for key in feature_dict:
                if key == seq_max_bucket_length:
                    feature_dict[key].append(features)
            # 输出10个实例
            if total_read <= 10:
                logging.info("*** Example ***")
                logging.info("source tokens: %s", " ".join(
                    [convert_to_printable(x) for x in instance.source_tokens]))
                logging.info("target tokens: %s", " ".join(
                    [convert_to_printable(x) for x in instance.target_tokens]))

                for feature_name in features.keys():
                    feature = features[feature_name]
                    logging.info("%s: %s", feature_name, feature)
# 定义保存MindRecord文件格式
for i in args.bucket:
    if args.num_splits == 1:
        output_file_name = output_file + '_' + str(i)
    else:
        output_file_name = output_file + '_' + str(i) + '_'
    writer = FileWriter(output_file_name, args.num_splits)
    # 定义写入格式
    data_schema = {"source_ids": {"type": "int64", "shape": [-1]},
                   "source_mask": {"type": "int64", "shape": [-1]},
                   "target_ids": {"type": "int64", "shape": [-1]},
                   "target_mask": {"type": "int64", "shape": [-1]}
                   }
    writer.add_schema(data_schema, "gru")
    features_ = feature_dict[i]
    # 写入
    logging.info("Bucket length %d has %d samples, start writing...", i, len(features_))
    for item in features_:
        writer.write_raw_data([item])
        total_written += 1
    writer.commit()
logging.info("Wrote %d total instances", total_written)
```

输出：

```python
INFO:root:*** Read from input files ***
INFO:root:*** Write to output files ***
INFO:root: nltk_mindrecord/mindrecord
INFO:root:*** Reading from nltk_predata/train.de.tok ***
INFO:root:*** Example ***
INFO:root:source tokens: zwei junge weiße männer sind im freien in der nähe vieler büsche .
INFO:root:target tokens: zwei junge weiße männer sind im freien in der nähe vieler büsche .
INFO:root:source_ids: [ 2 18 26 247 30 85 20 84 7 15 115 5633 3245 4
3 1 1 1 1 1 1 1 1 1 1 1 1 1
1 1 1 1]
INFO:root:source_mask: [1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
INFO:root:target_ids: [2 0 0 0 0 0 0 0 6 0 0 0 0 5 3 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1]
INFO:root:target_mask: [1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
INFO:root:*** Example ***
INFO:root:source tokens: mehrere männer mit schutzhelmen bedienen ein antriebsradsystem .
INFO:root:target tokens: mehrere männer mit schutzhelmen bedienen ein antriebsradsystem .
INFO:root:source_ids: [ 2 76 30 11 859 2163 5 0 4 3 1 1 1 1
1 1 1 1 1 1 1 1 1 1 1 1 1 1
1 1 1 1]
INFO:root:source_mask: [1 1 1 1 1 1 1 1 1 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
INFO:root:target_ids: [2 0 0 0 0 0 0 0 5 3 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1]
INFO:root:target_mask: [1 1 1 1 1 1 1 1 1 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
INFO:root:*** Example ***
INFO:root:source tokens: ein kleines mädchen klettert in ein spielhaus aus holz .
INFO:root:target tokens: ein kleines mädchen klettert in ein spielhaus aus holz .
INFO:root:source_ids: [ 2 5 66 25 218 7 5 5634 54 515 4 3 1 1
1 1 1 1 1 1 1 1 1 1 1 1 1 1
1 1 1 1]
INFO:root:source_mask: [1 1 1 1 1 1 1 1 1 1 1 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
INFO:root:target_ids: [2 0 0 0 0 6 0 0 0 0 5 3 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1]
INFO:root:target_mask: [1 1 1 1 1 1 1 1 1 1 1 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
```



## `DataLoader`



我们将使用`MindSpore`特定函数`MindDataset`。 具体来说，正如文档所说：用户可以将非标准的数据集和常用的数据集转换为MindSpore数据格式，即MindRecord，从而方便地加载到MindSpore中进行训练。


```python

def random_teacher_force(source_ids, target_ids, target_mask):
    teacher_force = np.random.random() < 0.5
    teacher_force_array = np.array([teacher_force], dtype=bool)
    return source_ids, target_ids, teacher_force_array

# data to dataset
def create_gru_dataset(epoch_count=1, batch_size=1, rank_size=1, rank_id=0, do_shuffle=True, dataset_path=None,
                       is_training=True):
    """创建数据集"""
    dataset = ds.MindDataset(dataset_path,
                        columns_list=["source_ids", "target_ids",
                                      "target_mask"],
                        shuffle=do_shuffle, num_parallel_workers=10, num_shards=rank_size, shard_id=rank_id)
    operations = random_teacher_force
    dataset = dataset.map(operations=operations, input_columns=["source_ids", "target_ids", "target_mask"],
                output_columns=["source_ids", "target_ids", "teacher_force"],
                column_order=["source_ids", "target_ids", "teacher_force"])
    type_cast_op = deC.TypeCast(mstype.int32)
    type_cast_op_bool = deC.TypeCast(mstype.bool_)
    # 完成数据格式映射
    dataset = dataset.map(operations=type_cast_op, input_columns="source_ids")
    dataset = dataset.map(operations=type_cast_op, input_columns="target_ids")
    dataset = dataset.map(operations=type_cast_op_bool, input_columns="teacher_force")
    dataset = dataset.batch(batch_size, drop_remainder=True)
    dataset = dataset.repeat(1)
    return dataset

```

### 读取数据
通过读取生成的MindRecord数据，我们可以得到接下来要处理的数据集和所要处理数据集的尺寸。


```python
# 创建数据集并输出数据大小 
rank = 0
device_num = 1
mindrecord_file = "nltk_mindrecord/mindrecord_32"
# 判断文件合理性
if not os.path.exists(mindrecord_file):
    print("dataset file {} not exists, please check!".format(mindrecord_file))
# 读取mindrecord转换成dataset
dataset = create_gru_dataset(epoch_count=9, batch_size=16,
                             dataset_path=mindrecord_file, rank_size=device_num,
                             rank_id=rank)
# 输出数据集大小
dataset_size = dataset.get_dataset_size()
print("dataset size is {}".format(dataset_size))
```

输出：

```python
dataset size is 3617
```



## 定义我们的`nn.Cell`和`Optimizer`

接下来的部分以`MindDatasets`转换的数据集构建了数据集并定义了迭代器，本教程的其余部分仅将模型定义为`nn.Cell`以及`Optimizer`，然后对其进行训练。

如果需要了解关于该模型的更多细节，可以在[这里](https://gitee.com/wwx1050661/mindspore/tree/master/model_zoo/offcial/nlp/gru)找到注释更多的版本。

注意：此模型目前仅可用于语言翻译的示例模型， 之所以选择它是符合该教程的流程标准，而不是因为它是一个可以用于翻译的推荐模型。 如您所知，目前最先进的模型基于`transformer`；更多细节您可以在MindSpore 的实现[`Transformer`](https://gitee.com/wwx1050661/mindspore/tree/master/model_zoo/offcial/nlp/transformer)的功能了解， 该模型中值得注意的是，以下模型中使用的`attention`与`transformer`模型中存在的多头自我注意不同。

### 定义gru网络和全链接层的权重
在定义网络前我们需要对全链接层和GRU网络中的权重进行定义。


```python
def gru_default_state(batch_size, input_size, hidden_size, num_layers=1, bidirectional=False):
    '''初始化GRU网络权重'''
    stdv = 1 / math.sqrt(hidden_size)
    weight_i = Parameter(Tensor(
        np.random.uniform(-stdv, stdv, (input_size, 3*hidden_size)).astype(np.float32)), name='weight_i')
    weight_h = Parameter(Tensor(
        np.random.uniform(-stdv, stdv, (hidden_size, 3*hidden_size)).astype(np.float32)), name='weight_h')
    bias_i = Parameter(Tensor(
        np.random.uniform(-stdv, stdv, (3*hidden_size)).astype(np.float32)), name='bias_i')
    bias_h = Parameter(Tensor(
        np.random.uniform(-stdv, stdv, (3*hidden_size)).astype(np.float32)), name='bias_h')
    init_h = Tensor(np.zeros((batch_size, hidden_size)).astype(np.float16))
    return weight_i, weight_h, bias_i, bias_h, init_h

def dense_default_state(in_channel, out_channel):
    '''初始化全链接层权重'''
    stdv = 1 / math.sqrt(in_channel)
    weight = Tensor(np.random.uniform(-stdv, stdv, (out_channel, in_channel)).astype(np.float32))
    bias = Tensor(np.random.uniform(-stdv, stdv, (out_channel)).astype(np.float32))
    return weight, bias


```

### 定义Encoder层和Decoder网络
因为Seq2Seq的网络采用了Encoder-Decoder架构，所以需要为Encoder和Decoder层分别定义一个网络。这边采用双向门控循环单元`BidirectionGRU`作为Encoder层。


```python

import mindspore.nn as nn
import mindspore.ops.operations as P
import mindspore.common.dtype as mstype
# 定义bidirectionGRU
class BidirectionGRU(nn.Cell):
    '''
    定义bidirectionGRU网络
    '''
    def __init__(self,is_training=True):
        super(BidirectionGRU, self).__init__()
        if is_training:
            self.batch_size = 16
        else:
            self.batch_size = 1
        self.embedding_size = 256
        self.hidden_size = 512
        self.weight_i, self.weight_h, self.bias_i, self.bias_h, self.init_h = gru_default_state(self.batch_size,
                                                                                                self.embedding_size,
                                                                                                self.hidden_size)
        self.weight_bw_i, self.weight_bw_h, self.bias_bw_i, self.bias_bw_h, self.init_bw_h = \
            gru_default_state(self.batch_size, self.embedding_size, self.hidden_size)
        self.reverse = P.ReverseV2(axis=[1])
        self.concat = P.Concat(axis=2)
        self.squeeze = P.Squeeze(axis=0)
        self.rnn = P.DynamicGRUV2()
        self.text_len = 32
        self.cast = P.Cast()

    def construct(self, x):
        '''
        BidirectionGRU结构构造
        '''
        x = self.cast(x, mstype.float16)
        y1, _, _, _, _, _ = self.rnn(x, self.weight_i, self.weight_h, self.bias_i, self.bias_h, None, self.init_h)
        bw_x = self.reverse(x)
        y1_bw, _, _, _, _, _ = self.rnn(bw_x, self.weight_bw_i,
                                        self.weight_bw_h, self.bias_bw_i, self.bias_bw_h, None, self.init_bw_h)
        y1_bw = self.reverse(y1_bw)
        output = self.concat((y1, y1_bw))
        hidden = self.concat((y1[self.text_len-1:self.text_len:1, ::, ::],
                              y1_bw[self.text_len-1:self.text_len:1, ::, ::]))
        hidden = self.squeeze(hidden)
        return output, hidden


```

GRU 背后的原理与 LSTM 非常相似，即用门控机制控制输入、记忆等信息而在当前时间步做出预测，本文我们要通过继承`nn.Cell`来定义`GRU`作为seq2seq模型的Decoder层。


```python

# 定义GRU的decoder网络
class GRU(nn.Cell):
    '''
    定义GRU 网络
    '''
    def __init__(self,is_training=True):
        super(GRU, self).__init__()
        if is_training:
            self.batch_size = 16
        else:
            self.batch_size = 1
        self.embedding_size = 256
        self.hidden_size = 512
        self.weight_i, self.weight_h, self.bias_i, self.bias_h, self.init_h = \
            gru_default_state(self.batch_size, self.embedding_size + self.hidden_size*2, self.hidden_size)
        self.rnn = P.DynamicGRUV2()
        self.cast = P.Cast()

    def construct(self, x):
        '''
        GRU网络构造
        '''
        x = self.cast(x, mstype.float16)
        y1, h1, _, _, _, _ = self.rnn(x, self.weight_i, self.weight_h, self.bias_i, self.bias_h, None, self.init_h)
        return y1, h1
```

### 定义attention机制
Attention注意力机制被引入的主要目的是为了解决由长序列到定长向量转化而造成的信息损失瓶颈。Attention机制跟人类翻译文章的时候思路有些相似：将注意力关注于我们翻译部分相对应的上下文。所以Attention模型当我们翻译当前词语时，我们会寻找源语句中相对应的几个词语，并结合之前的已经翻译的部分做出相应的翻译。

为了解决相同的问题，我们也引入`attention`机制



```python
class Attention(nn.Cell):
    '''
    注意力模块
    '''
    def __init__(self):
        super(Attention, self).__init__()
        self.text_len = 32
        self.attn = nn.Dense(in_channels=512 * 3,
                             out_channels=512).to_float(mstype.float16)
        self.fc = nn.Dense(512, 1, has_bias=False).to_float(mstype.float16)
        self.expandims = P.ExpandDims()
        self.tanh = P.Tanh()
        self.softmax = P.Softmax()
        self.tile = P.Tile()
        self.transpose = P.Transpose()
        self.concat = P.Concat(axis=2)
        self.squeeze = P.Squeeze(axis=2)
        self.cast = P.Cast()
    def construct(self, hidden, encoder_outputs):
        '''
        注意力模块
        '''
        hidden = self.expandims(hidden, 1)
        hidden = self.tile(hidden, (1, self.text_len, 1))
        encoder_outputs = self.transpose(encoder_outputs, (1, 0, 2))
        out = self.concat((hidden, encoder_outputs))
        out = self.attn(out)
        energy = self.tanh(out)
        attention = self.fc(energy)
        attention = self.squeeze(attention)
        attention = self.cast(attention, mstype.float32)
        attention = self.softmax(attention)
        attention = self.cast(attention, mstype.float16)
        return attention

```

### 定义encoder架构部分
模型构建主要包括Encoder层与Decoder层。在Encoder层，首先我们需要定义输入的`tensor`，同时要对字母进行`Embedding`，再输入到RNN层。现在我们来定义`Encoder`部分,该部分将前面定义的`BidirectionGRU`网络激活以此来完成encode任务



```python

class Encoder(nn.Cell):
    '''
    定义编码模块结构
    '''
    def __init__(self, is_training=True):
        super(Encoder, self).__init__()
        self.hidden_size = 512
        self.vocab_size = 8154
        self.embedding_size = 256
        self.embedding = nn.Embedding(self.vocab_size, self.embedding_size)
        # 引入BidirctionGRU网络
        self.rnn = BidirectionGRU(is_training=is_training).to_float(mstype.float16)
        self.fc = nn.Dense(2*self.hidden_size, self.hidden_size).to_float(mstype.float16)
        self.shape = P.Shape()
        self.transpose = P.Transpose()
        self.p = P.Print()
        self.cast = P.Cast()
        self.text_len = 32
        self.squeeze = P.Squeeze(axis=0)
        self.tanh = P.Tanh()

    def construct(self, src):
        '''
        构造编码模块网络
        '''
        embedded = self.embedding(src)
        embedded = self.transpose(embedded, (1, 0, 2))
        embedded = self.cast(embedded, mstype.float16)
        output, hidden = self.rnn(embedded)
        hidden = self.fc(hidden)
        hidden = self.tanh(hidden)
        return output, hidden

```

### 定义decoder架构部分
在Decoder端，我们主要要完成以下几件事情：

对target数据进行处理

Embedding操作

构造Decoder层

现在我们来定义`Decoder`部分,该部分将前面定义的`GRU`网络激活并将`attention`模块引入以此来完成Decode任务


```python
class Decoder(nn.Cell):
    '''
    定义解码模块结构
    '''
    def __init__(self,is_training=True):
        super(Decoder, self).__init__()
        self.hidden_size = 512
        self.vocab_size = 6113
        self.embedding_size = 256
        self.embedding = nn.Embedding(self.vocab_size, self.embedding_size)
        # 初始化GRU网络
        self.rnn = GRU(is_training=is_training).to_float(mstype.float16)
        self.text_len = 32
        self.shape = P.Shape()
        self.transpose = P.Transpose()
        self.p = P.Print()
        self.cast = P.Cast()
        self.concat = P.Concat(axis=2)
        self.squeeze = P.Squeeze(axis=0)
        self.expandims = P.ExpandDims()
        self.log_softmax = P.LogSoftmax(axis=1)
        weight, bias = dense_default_state(self.embedding_size+self.hidden_size*3, self.vocab_size)
        self.fc = nn.Dense(self.embedding_size+self.hidden_size*3, self.vocab_size,
                           weight_init=weight, bias_init=bias).to_float(mstype.float16)
        # 引入Attention模块
        self.attention = Attention()
        self.bmm = P.BatchMatMul()
        self.dropout = nn.Dropout(0.7)
        self.expandims = P.ExpandDims()
    def construct(self, inputs, hidden, encoder_outputs):
        '''
        构造解码模块
        '''
        embedded = self.embedding(inputs)
        embedded = self.transpose(embedded, (1, 0, 2))
        embedded = self.cast(embedded, mstype.float16)
        attn = self.attention(hidden, encoder_outputs)
        attn = self.expandims(attn, 1)
        encoder_outputs = self.transpose(encoder_outputs, (1, 0, 2))
        weight = self.bmm(attn, encoder_outputs)
        weight = self.transpose(weight, (1, 0, 2))
        emd_con = self.concat((embedded, weight))
        output, hidden = self.rnn(emd_con)
        out = self.concat((embedded, output, weight))
        out = self.squeeze(out)
        hidden = self.squeeze(hidden)
        prediction = self.fc(out)
        prediction = self.dropout(prediction)
        prediction = self.cast(prediction, mstype.float32)
        prediction = self.cast(prediction, mstype.float32)
        pred_prob = self.log_softmax(prediction)
        pred_prob = self.expandims(pred_prob, 0)
        return pred_prob, hidden
```

## 定义seq2seq网络
通过拥有`BidirectionGRU`的encode模块和`GRU`的decode模块，终于达成了我们所需的所有序列到序列网络的所有架构模块，目前我们要做的就是将它们放入我们的最后一个网络：序列到序列网络。





```python
class Seq2Seq(nn.Cell):
    '''
    定义序列到序列网络结构
    '''
    def __init__(self,is_training=True):
        super(Seq2Seq, self).__init__()
        if is_training:
            self.batch_size = 16
        else:
            self.batch_size = 1
        # 将encoder和decoder带入到网络中
        self.encoder = Encoder(is_training=is_training)
        self.decoder = Decoder(is_training=is_training)
        self.expandims = P.ExpandDims()
        self.dropout = nn.Dropout()
        self.shape = P.Shape()
        self.concat = P.Concat(axis=0)
        self.argmax = P.ArgMaxWithValue(axis=1, keep_dims=True)
        self.squeeze = P.Squeeze(axis=0)
        self.sos = Tensor(np.ones((self.batch_size, 1))*2, mstype.int32)
        self.select = P.Select()
        self.text_len = 32

    def construct(self, encoder_inputs, decoder_inputs, teacher_force):
        '''
        构造序列到序列网络
        '''
        decoder_input = self.sos
        encoder_output, hidden = self.encoder(encoder_inputs)
        decoder_hidden = hidden
        decoder_outputs = ()
        for i in range(1, self.text_len):
            decoder_output, decoder_hidden = self.decoder(decoder_input, decoder_hidden, encoder_output)
            decoder_outputs += (decoder_output,)
            if self.training:
                decoder_input_force = decoder_inputs[::, i:i+1]
                decoder_input_top1, _ = self.argmax(self.squeeze(decoder_output))
                decoder_input = self.select(teacher_force, decoder_input_force, decoder_input_top1)
            else:
                decoder_input, _ = self.argmax(self.squeeze(decoder_output))
        outputs = self.concat(decoder_outputs)
        return outputs


```


```python
network = Seq2Seq()
```

注意：特别是对语言翻译模型的表现进行评分时，我们必须告诉`nn.loss.loss._Loss`函数我们需要定如何计算loss。


```python
import mindspore.ops.operations as P
from mindspore.nn.loss.loss import _Loss
from mindspore.ops import functional as F

class NLLLoss(_Loss):
    '''
       NLLLoss function
    '''
    def __init__(self, reduction='mean'):
        super(NLLLoss, self).__init__(reduction)
        self.one_hot = P.OneHot()
        self.reduce_sum = P.ReduceSum()

    def construct(self, logits, label):
        label_one_hot = self.one_hot(label, F.shape(logits)[-1], F.scalar_to_array(1.0), F.scalar_to_array(0.0))
        loss = self.reduce_sum(-1.0 * logits * label_one_hot, (1,))
        return self.get_loss(loss)


```

## 定义带有Loss值的GRU计算方法
通过定义`GRUWithLossCell`方法类来将`loss`类和`Seq2Seq`方法合并，定义为新的`cell`方法。该方法需要提供三个参数：
encoder_inputs：`encoder`的输入
decoder_inputs：`decoder`的输出
teacher_force ：指导flag




```python
class GRUWithLossCell(nn.Cell):
    """
    配有loss计算的GRU网络
    """
    def __init__(self, network):
        super(GRUWithLossCell, self).__init__()
        self.network = network
        self.loss = NLLLoss()
        self.logits_shape = (-1, 8154)
        self.reshape = P.Reshape()
        self.cast = P.Cast()
        self.mean = P.ReduceMean()
        self.text_len = 32
        self.split = P.Split(axis=0, output_num=32-1)
        self.squeeze = P.Squeeze()
        self.add = P.AddN()
        self.transpose = P.Transpose()
        self.shape = P.Shape()
    def construct(self, encoder_inputs, decoder_inputs, teacher_force):
        logits = self.network(encoder_inputs, decoder_inputs, teacher_force)
        logits = self.cast(logits, mstype.float32)
        loss_total = ()
        decoder_targets = decoder_inputs
        decoder_output = logits
        for i in range(1, self.text_len):
            loss = self.loss(self.squeeze(decoder_output[i-1:i:1, ::, ::]), decoder_targets[:, i])
            loss_total += (loss,)
        loss = self.add(loss_total) / self.text_len
        return loss

```


```python
network = GRUWithLossCell(network)
```

### 定义动态学习率生成器
这边需要定义三个学习率方法函数:

线性变化学习率方法`linear_warmup_learning_rate`

基于cos线学习率变换方法`a_cosine_learning_rate`

以及学习率变化器`dynamic_lr`


```python
import math

def linear_warmup_learning_rate(current_step, warmup_steps, base_lr, init_lr):
    """线性学习率变化"""
    lr_inc = (float(base_lr) - float(init_lr)) / float(warmup_steps)
    learning_rate = float(init_lr) + lr_inc * current_step
    return learning_rate

def a_cosine_learning_rate(current_step, base_lr, warmup_steps, total_steps):
    """cos曲线学习率变化"""
    decay_steps = total_steps - warmup_steps
    linear_decay = (total_steps - current_step) / decay_steps
    cosine_decay = 0.5 * (1 + math.cos(math.pi * 2 * 0.47 * current_step / decay_steps))
    decayed = linear_decay * cosine_decay + 0.00001
    learning_rate = decayed * base_lr
    return learning_rate

def dynamic_lr(base_step):
    """学习率变化生成器"""
    base_lr = 0.001
    total_steps = int(base_step * 30)
    warmup_steps = int(300)
    lr = []
    for i in range(total_steps):
        if i < warmup_steps:
            lr.append(linear_warmup_learning_rate(i, warmup_steps, base_lr, base_lr * 300))
        else:
            lr.append(a_cosine_learning_rate(i, base_lr, warmup_steps, total_steps))
    return lr 

lr = dynamic_lr(dataset_size)
```

### 定义修剪梯度类
#### 定义修剪梯度


```python
from mindspore import Tensor, Parameter, ParameterTuple, context
import mindspore.nn as nn
import mindspore.ops.operations as P
from mindspore.ops import composite as C
from mindspore.ops import functional as F
import mindspore.common.dtype as mstype
from mindspore.context import ParallelMode
from mindspore.nn.wrap.grad_reducer import DistributedGradReducer
from mindspore.parallel._utils import _get_device_num, _get_parallel_mode, _get_gradients_mean
grad_scale = C.MultitypeFuncGraph("grad_scale")
reciprocal = P.Reciprocal()
GRADIENT_CLIP_TYPE = 1
GRADIENT_CLIP_VALUE = 1.0
class ClipGradients(nn.Cell):
    """
    修剪梯度
    """
    def __init__(self):
        super(ClipGradients, self).__init__()
        self.clip_by_norm = nn.ClipByNorm()
        self.cast = P.Cast()
        self.dtype = P.DType()
    def construct(self,
                  grads,
                  clip_type,
                  clip_value):
        """定义修剪梯度方法"""
        if clip_type not in (0, 1):
            return grads
        new_grads = ()
        # 循环梯度元祖列表
        for grad in grads:
            dt = self.dtype(grad)
            if clip_type == 0:
                t = C.clip_by_value(grad, self.cast(F.tuple_to_array((-clip_value,)), dt),
                                    self.cast(F.tuple_to_array((clip_value,)), dt))
            else:
                t = self.clip_by_norm(grad, self.cast(F.tuple_to_array((clip_value,)), dt))
            t = self.cast(t, dt)
            new_grads = new_grads + (t,)
        return new_grads
```

#### 修剪梯度后需要准备

因为梯度每次需要传入的所需数据格式不同，这边采用修饰器方法`grad_scale`和`grad_overflow`重新定义输入格式，分别为：

grad_scale:(scale->Tensor， grad->Tensor)

grad_overflow:(grad-> Tensor)

定义后方便我们后续的修剪梯度


```python
@grad_scale.register("Tensor", "Tensor")
def tensor_grad_scale(scale, grad):
    return grad * F.cast(reciprocal(scale), F.dtype(grad))

_grad_overflow = C.MultitypeFuncGraph("_grad_overflow")
grad_overflow = P.FloatStatus()

@_grad_overflow.register("Tensor")
def _tensor_grad_overflow(grad):
    return grad_overflow(grad)
```

# 定义GRU带有loss值的单步训练pipline

当所有的准备完整后，我们开始正式定义我们一次训练所需要的pipline，于是定义了`GRUTrainOneStepWithLossScaleCell`类用来封装我们对于GRU训练的封装，该类主要是实现了如下功能：

在训练网络中添加优化，然后通过调用construct函数来创建反向图定义执行计算




```python
class GRUTrainOneStepWithLossScaleCell(nn.Cell):
    """
    GRU网络训练的封装.
    """
    def __init__(self, network, optimizer, scale_update_cell=None):
        super(GRUTrainOneStepWithLossScaleCell, self).__init__(auto_prefix=False)
        self.network = network
        self.network.set_grad()
        self.network.add_flags(defer_inline=True)
        self.weights = ParameterTuple(network.trainable_params())
        self.optimizer = optimizer
        self.grad = C.GradOperation(get_by_list=True,
                                    sens_param=True)
        self.reducer_flag = False
        self.allreduce = P.AllReduce()

        self.parallel_mode = _get_parallel_mode()
        if self.parallel_mode not in ParallelMode.MODE_LIST:
            raise ValueError("Parallel mode does not support: ", self.parallel_mode)
        if self.parallel_mode in [ParallelMode.DATA_PARALLEL, ParallelMode.HYBRID_PARALLEL]:
            self.reducer_flag = True
        self.grad_reducer = None
        if self.reducer_flag:
            mean = _get_gradients_mean()
            degree = _get_device_num()
            self.grad_reducer = DistributedGradReducer(optimizer.parameters, mean, degree)
        self.is_distributed = (self.parallel_mode != ParallelMode.STAND_ALONE)
        self.clip_gradients = ClipGradients()
        self.cast = P.Cast()
        if context.get_context("device_target") == "GPU":
            self.gpu_target = True
            self.float_status = P.FloatStatus()
            self.addn = P.AddN()
            self.reshape = P.Reshape()
        else:
            self.gpu_target = False
            self.alloc_status = P.NPUAllocFloatStatus()
            self.get_status = P.NPUGetFloatStatus()
            self.clear_before_grad = P.NPUClearFloatStatus()
        self.reduce_sum = P.ReduceSum(keep_dims=False)
        self.base = Tensor(1, mstype.float32)
        self.less_equal = P.LessEqual()
        self.hyper_map = C.HyperMap()

        self.loss_scale = None
        self.loss_scaling_manager = scale_update_cell
        if scale_update_cell:
            self.loss_scale = Parameter(Tensor(scale_update_cell.get_loss_scale(), dtype=mstype.float32))

    @C.add_flags(has_effect=True)
    def construct(self,
                  encoder_inputs,
                  decoder_inputs,
                  teacher_force,
                  sens=None):
        """定义执行计算方法."""

        weights = self.weights
        loss = self.network(encoder_inputs,
                            decoder_inputs,
                            teacher_force)
        init = False
        if not self.gpu_target:
            # 分配状态
            init = self.alloc_status()
            # 清理溢出缓存
            self.clear_before_grad(init)
        if sens is None:
            scaling_sens = self.loss_scale
        else:
            scaling_sens = sens
        grads = self.grad(self.network, weights)(encoder_inputs,
                                                 decoder_inputs,
                                                 teacher_force,
                                                 self.cast(scaling_sens,
                                                           mstype.float32))

        grads = self.hyper_map(F.partial(grad_scale, scaling_sens), grads)
        grads = self.clip_gradients(grads, GRADIENT_CLIP_TYPE, GRADIENT_CLIP_VALUE)
        if self.reducer_flag:
            # 梯度下降
            grads = self.grad_reducer(grads)
        if not self.gpu_target:
            self.get_status(init)
            # 计算溢出缓冲区元素合，0为未溢出，大于0为溢出状态
            flag_sum = self.reduce_sum(init, (0,))
        else:
            flag_sum = self.hyper_map(F.partial(_grad_overflow), grads)
            flag_sum = self.addn(flag_sum)
            # 将溢出和转换为标量
            # convert flag_sum to scalar
            flag_sum = self.reshape(flag_sum, (()))

        if self.is_distributed:
            # 计算设备溢出合
            flag_reduce = self.allreduce(flag_sum)
            cond = self.less_equal(self.base, flag_reduce)
        else:
            cond = self.less_equal(self.base, flag_sum)
        overflow = cond
        if sens is None:
            overflow = self.loss_scaling_manager(self.loss_scale, cond)
        if overflow:
            succ = False
        else:
            succ = self.optimizer(grads)
        ret = (loss, cond, scaling_sens)
        return F.depend(ret, succ)
    
```

现在，来给我们的训练模式定义优化器`opt`和标量混合精度策略机制`scale_manager`，并将这两者和网络作为参数变量放入到我们的训练中


```python
from mindspore.nn.optim import Adam
opt = Adam(network.trainable_params(), learning_rate=lr)
from mindspore.train.loss_scale_manager import DynamicLossScaleManager
scale_manager = DynamicLossScaleManager(init_loss_scale=1024,
                                        scale_factor=2,
                                        scale_window=2000)
update_cell = scale_manager.get_update_cell()
netwithgrads = GRUTrainOneStepWithLossScaleCell(network, opt, update_cell)
```


### 定义监控函数
为了确认该模型的有效性和收敛性我们需要定义监控函数来实时对模型的loss值进行观察，如果中间loss计算错误（NAN或者INF）便停止模型的训练，如果预打印次数做空则也报错误并停止运算


```python
from mindspore.train.callback import Callback, CheckpointConfig, ModelCheckpoint, TimeMonitor
class LossCallBack(Callback):
    """
   监视训练中的损失
    """
    def __init__(self, per_print_times=1, rank_id=0):
        super(LossCallBack, self).__init__()
        if not isinstance(per_print_times, int) or per_print_times < 0:
            raise ValueError("print_step must be int and >= 0.")
        self._per_print_times = per_print_times
        self.rank_id = rank_id
        global time_stamp_init, time_stamp_first
        if not time_stamp_init:
            time_stamp_first = get_ms_timestamp()
            time_stamp_init = True

    def step_end(self, run_context):
        """
        记录到loss_rank_id.log文档loss记录
        """
        global time_stamp_first
        time_stamp_current = get_ms_timestamp()
        cb_params = run_context.original_args()
        print("time: {}, epoch: {}, step: {}, outputs are {}, loss: {}".format(time_stamp_current - time_stamp_first,
                                                                     cb_params.cur_epoch_num,
                                                                     cb_params.cur_step_num,
                                                                     str(cb_params.net_outputs),
                                                                     str(cb_params.net_outputs[0].asnumpy())))
        with open("./loss_{}.log".format(self.rank_id), "a+") as f:
            f.write("time: {}, epoch: {}, step: {}, loss: {}, overflow: {}, loss_scale: {}".format(
                time_stamp_current - time_stamp_first,
                cb_params.cur_epoch_num,
                cb_params.cur_step_num,
                str(cb_params.net_outputs[0].asnumpy()),
                str(cb_params.net_outputs[1].asnumpy()),
                str(cb_params.net_outputs[2].asnumpy())))
            f.write('\n')

```

定义时间记录和ckpt文件保存方法


```python
def get_ms_timestamp():
    t = time.time()
    return int(round(t * 1000))
time_stamp_init = False
time_stamp_first = 0
time_cb = TimeMonitor(data_size=dataset_size)
loss_cb = LossCallBack(rank_id=rank)
cb = [time_cb, loss_cb]
ckpt_config = CheckpointConfig(save_checkpoint_steps=10*dataset_size,
                               keep_checkpoint_max=30)
save_ckpt_path = os.path.join(args.outputs_dir, 'ckpt_'+str(0)+'/')
ckpt_cb = ModelCheckpoint(config=ckpt_config,
                          directory=save_ckpt_path,
                          prefix='{}'.format(0))
cb += [ckpt_cb]

```

至此，我们实现了一个基本的序列到序列模型，Encoder通过对输入序列的学习，将学习到的信息转化为一个状态向量传递给Decoder，Decoder再基于这个输入得到输出。
最后，我们可以训练和评估该模型：


```python
netwithgrads.set_train(True)
model = Model(netwithgrads)
model.train(9, dataset, callbacks=cb, dataset_sink_mode=True)
```

结果如下：
```py
time: 295568, epoch: 1, step: 3617, loss: 44.72535, overflow: False, loss_scale: 2048.0
time: 433144, epoch: 2, step: 7234, loss: 9.692089, overflow: False, loss_scale: 8192.0
time: 570487, epoch: 3, step: 10851, loss: 7.9861655, overflow: False, loss_scale: 32768.0
time: 707772, epoch: 4, step: 14468, loss: 7.3073406, overflow: False, loss_scale: 131072.0
time: 845222, epoch: 5, step: 18085, loss: 10.868818, overflow: False, loss_scale: 524288.0
time: 982747, epoch: 6, step: 21702, loss: 8.94546, overflow: False, loss_scale: 1048576.0
time: 1120184, epoch: 7, step: 25319, loss: 5.6173162, overflow: False, loss_scale: 4194304.0
time: 1257522, epoch: 8, step: 28936, loss: 4.893917, overflow: False, loss_scale: 16777216.0
time: 1394913, epoch: 9, step: 32553, loss: 4.632412, overflow: False, loss_scale: 67108864.0
```
