# README

Usage:
Please download the MINDIR model and the test data for evaluating with ascend-310 by https://pan.baidu.com/s/1H25JFPXyVeP-39JeX4yhFA
Extraction code：yxr4

```bash
cd ascend310_infer
cmake . -DMINDSPORE_PATH=`pip3 show mindspore-ascend | grep Location | awk '{print $2"/mindspore"}' | xargs realpath`
make
./main
```
