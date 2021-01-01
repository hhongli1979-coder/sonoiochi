使用基于AST的方案进行脚本迁移，将Pytorch模型文件转换为MindSpore模型文件，再用MindSpore官网中的 算子匹配 ==> API映射 来
修改不支持的算子。
# ///表示修改
# ////表示新增

使用CIFAR10数据集进行验证，数据集文件夹下包括train文件夹和test文件夹，分别存放训练集数据和测试集数据。

main.py是训练脚本文件，model_cifar10_ms.py是模型文件。

运行程序的命令为：bash train.sh，或者：
python main.py \
            --hymenoptera_path "./cifar10" \
            --epochs 5 \
            --lr 0.01

其中hymenoptera_path为CIFAR10数据集所在路径。