本模型中训练得到的checkpoint文件精度为：

top1:0.7429

top5:0.9198

运行run_train.sh脚本可以在GPU环境下开始训练，run_eval.sh进行预测评估

脚本中的data_url为数据集的路径，需要符合ImageNet的格式（train和val文件夹的上一层路径），run_eval.sh中的load_weight参数为训练好的ckpt文件