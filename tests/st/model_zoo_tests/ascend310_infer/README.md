# 310 Inference

## build

```shell
mkdir build && cd build
cmake .. -DMINDSPORE_PATH=`pip3 show mindspore-ascend | grep Location | awk '{print $2"/mindspore"}' | xargs realpath`
make
```

## run

```shell
./main --device_id={} --mindir_path={} --dataset_path={}
```

