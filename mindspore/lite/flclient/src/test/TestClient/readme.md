# 端侧启动多server多client教程

- 将该目录下`TestClient.java`文件移动到路径`mindspore/lite/flclient/src/main/java/com/huawei/flclient`下

- 按照网上常用方式在idea中生成modules    `flclient.main`对应的jar包，并选择`TestClient.java`为主函数

- 修改该目录下`run.py`中jar包和数据的路径以及其他相关参数，保证正确（也可以在下一步指令中设置）

- 启动脚本指令

  ```
  python run.py --server_num=8  --worker_num=16 --use_elb=true
  ```

  server数量为8，client数量为16

- 关闭脚本

  ```
  python finish.py
  ```

  