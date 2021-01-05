使用基于AST的方案进行脚本迁移，将Pytorch模型文件转换为MindSpore模型文件，再用MindSpore官网中的 算子匹配 ==> API映射 来
修改不支持的算子。
# ///表示修改
# ////表示新增

ImageNet数据集太大，因此使用了hymenoptera数据集，这个数据集包括bees 和 ants两类图片，数据集文件夹下包括train文件夹和test文件夹，两个文件夹下又有ants文件夹和bees文件夹，对应文件夹下放对应类别的图片，要求图片后缀名为“.jpg”或".jpeg"，该数据集的下载链接为https://download.pytorch.org/tutorial/hymenoptera_data.zip。
train文件夹中的ants文件夹下有一张.gif格式的图片，需要手动删除。

train_imagenet.py是训练脚本文件，needed_model_imagenet_ms.py是模型文件。模型checkpoint太大上传失败。

运行程序的命令为：bash train.sh，或者：
python train_imagenet.py \
            --hymenoptera_path "./hymenoptera_data/" \
            --epochs 5 \
            --lr 0.01 \
            --class_num 2
其中hymenoptera_path为数据集所在路径。