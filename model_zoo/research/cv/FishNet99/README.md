使用基于AST的方案进行脚本迁移，将Pytorch模型文件转换为MindSpore模型文件，再用MindSpore官网中的 算子匹配 ==> API映射 来修改不支持的算子。
使用的Pytorch文件来自https://github.com/kevin-ssy/FishNet。

使用hymenoptera数据集进行验证，数据集文件夹下包括train文件夹和test文件夹，分别存放训练集数据和测试集数据。该数据集的下载链接为
https://download.pytorch.org/tutorial/hymenoptera_data.zip，要求图片后缀名为“.jpg”或".jpeg"或".JPEG"，train文件夹中的ants文件夹下有
一张.gif格式的图片，需要手动删除。


main.py是训练脚本文件，whole_model_own_ms_gai.py是模型文件。用动态图模式训练可以成功运行，用静态图模式会有问题。

运行程序的命令为：bash train.sh，或者：
python3.7 main.py \
            --hymenoptera_path "./hymenoptera_data" \
            --epochs 1 \
            --lr 0.01 \
            --class_num 2

其中hymenoptera_path为hymenoptera数据集所在路径，也可以用ImageNet数据集。