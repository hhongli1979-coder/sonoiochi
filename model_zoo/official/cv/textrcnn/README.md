# contents
# [TextRCNN 描述](#contents)
文本分类是需要自然语言处理的基础任务，传统的文本分类通常依赖人工提取的特征，例如，字典，知识库，词频
，tfidf等。相对于传统的文本分类方法，TextRCNN引入了循环神经网络来代替人工提取的特征，同时为了更好
地捕获上下文信息，TextRCNN采用了双向循环神经网络来借此学习到更深层次的信息。同时借助Max pooling层
来自动判断哪些是词语中的关键组成。

- [TextRCNN论文这地址](https://www.deeplearningitalia.com/wp-content/uploads/2018/03/Recurrent-Convolutional-Neural-Networks-for-Text-Classification.pdf)

# [Model Architecture](#contents)
TextRCNN包含词潜入层、双向LSTM、max pooling层和最终的全连接层。
注：受限于Mindspore算子支撑问题，将MaxPool1d改为了AvgPool1d算子，同时也得到了更好地模型表现。

# [Dataset](#contents)
Dataset used：[20Newsgroups](http://qwone.com/~jason/20Newsgroups/)
20newsgroups数据集是用于文本分类、文本挖据和信息检索研究的国际标准数据集之一。
数据集收集了大约20,000左右的新闻组文档，均匀分为20个不同主题的新闻组集合。
使用的是bydate版本。

# [Features](#contents)
精度采用的是分类准确率:Accuracy和F1

# [Environment Requirements](#contents)
- Hardware(ONLY GPU)
基于Mindspore1.0.0版本，只能运行在GPU上。这是由于Ascend芯片不支持LSTM算子，CPU不支持Embedding算子。
- Framework
 - [Mindspore](https://www.mindspore.cn/install)
 
# [Quick Start](#contents)
- running on GPU
```shell script
# run training example
python train.py --dataset_path=./20News > train.log 2>&1 &

# run distributed training example
bash scripts/run_train.sh ./20News

# run evaluation example
python eval.py --dataset_path=./20News > eval.log 2>&1 &
OR
bash /scripts/run_eval.sh ./20News
```

# [Script Description](#contents)
## Script and Sample Code
```
|-- model_zoo
    |--README.md
    |--TextRCNN
        |--README.md
        |--20News               //20News数据集
            |--data
               |--train.txt
               |--test.txt
               |--class.txt
        |--THUCNews             //THUCNews数据集
        |--scripts
            |--run_eval.sh      //评估脚本
            |--run_train.sh     //训练脚本
        |--src
            |--config.py        //配置模型及运行相关配置
            |--textrcnn.py      //TextRCNN网络模型结构
        |--train.py             //训练代码
        |--eval.py              //评估代码
        |--util.py              //公共代码
        |--build_data.py        //生成数据代码
```
## Script Parameters
所有的参数设置都可以在config.py中进行设置。
```
self.model_name = 'TextRCNN'
self.train_path = dataset + '/data/train.txt'
self.dev_path = dataset + '/data/dev.txt'
self.test_path = dataset + '/data/test.txt'
self.class_list = [x.strip() for x in open(
    dataset + '/data/class.txt', encoding='utf-8').readlines()]
self.vocab_path = dataset + '/data/vocab.pkl'
self.cb_path = dataset + '/checkpoints'
self.model_path = os.path.join(dataset, 'textrcnn.ckpt')
# 运行环境：Ascend, GPU, CPU
self.device = 'GPU'

# 深度学习的参数
self.num_classes = len(self.class_list)
self.n_vocab = 0
self.num_epochs = 60
self.batch_size = 128
self.pad_size = 128
self.learning_rate = 0.001
self.embedding_size = 50
self.hidden_size = 100
self.num_layers = 1
```

