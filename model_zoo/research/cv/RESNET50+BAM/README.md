ImageNet数据集太大，因此我使用的是hymenoptera数据集，这个数据集包括bees 和 ants两类图片，数据集文件夹下包括train文件夹和test文
件夹，两个文件夹下又有ants文件夹和bees文件夹，对应文件夹下放对应类别的图片，要求图片后缀名为“.jpg”或".jpeg"，该数据集的下载链
接为https://download.pytorch.org/tutorial/hymenoptera_data.zip。

train_imagenet.py是训练脚本文件，needed_model_imagenet_ms.py是模型文件。模型checkpoint太大上传失败。

运行程序的命令为：
python train_imagenet.py \
            --hymenoptera_path "./hymenoptera_data/" \
            --epochs 5 \
            --lr 0.01 \
            --class_num 2
其中hymenoptera_path为数据集所在路径。