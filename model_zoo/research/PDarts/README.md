首先需要准备数据，本模型训练脚本使用的是cifar10数据集，并且是binary格式的cifar-10-binary.tar.gz，可以从该链接下载https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz，下载后解压得到6个文件，然后创建train和val文件夹，把data_batch_1.bin、data_batch_2.bin、data_batch_3.bin这3个文件放入train文件夹中，data_batch_4.bin、data_batch_5.bin和test_batch.bin这3个文件放入val文件家中（原论文代码中是这样按照1:1的比例划分的）

准备好数据集，就可以使用scripts中的run_train_search.sh中的脚本启动训练，tmp_data_dir参数是train和val文件夹所在的目录

python train_search.py \
       --device_target Ascend \
       --tmp_data_dir cifar-10-binary \
       --save checkpoints \
       --add_layers 6 \
       --add_layers 12 \
       --dropout_rate 0.1 \
       --dropout_rate 0.4 \
       --dropout_rate 0.7 \
       --epochs 6 \
       --amp_level O3



注：本训练脚本第一个epoch启动时需要等待较长的时间，并不是报错，在modelarts的notebook中的mindspore1.0.0版本中测试通过，能够正常运行，但在依瞳环境的mindspore1.0.1上无法运行，等待 一段时间后会报出Response is empty的错误，这应该是环境或者版本的问题，所以测试的时候需要在modelarts的notebook中的mindspore1.0.0或者其它相同的环境版本测试。