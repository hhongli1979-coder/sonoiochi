# mindspore.multiprocessing

## 介绍

mindspore.multiprocessing用于创建多进程，其内部实现继承自python原生的multiprocessing模块，并重载了部分接口以支持mindspore使用fork方式创建多进程。

当使用mindspore.multiprocessing以fork方式创建多进程时，框架内部通过重载multiprocessing.Process的start()方法触发主进程fork前后的回调函数，并通过重载run()方法触发子进程fork后的回调函数。

- 在主进程fork发生时，主进程的回调函数会等待任务队列执行完毕，然后主动持有GIL锁，从而避免fork后子线程丢失导致子进程无法持有GIL锁。
- 在主进程fork发生后，主进程的回调函数会释放主动持有的GIL锁。
- 在子进程fork发生后，子进程的回调函数会释放主动持有的GIL锁，然后对框架内部的资源进行恢复和清理，并将后端重置为"CPU"。

当不使用fork方式创建多进程时，上述流程不会被触发。此时使用mindspore.multiprocessing创建多进程的执行流程和使用python原生的multiprocessing模块的流程完全一致。

由于mindspore.multiprocessing继承自python原生的multiprocessing模块，其接口用法和原生模块完全兼容。因此，此处不对原生接口进行重复描述，接口的详细介绍和使用方式请参考[multiprocessing](https://docs.python.org/3/library/multiprocessing.html)。

## 样例

``` python
from mindspore import Tensor, ops
import mindspore.multiprocessing as multiprocessing

def child_process(queue):
    x = Tensor(2.0)
    y = ops.log(x)
    queue.put(y)
    return

if __name__ == '__main__':
    multiprocessing.set_start_method("fork", force=True)
    queue = multiprocessing.Queue()
    process = multiprocessing.Process(target=child_process, args=(queue,))
    process.start()
    process.join()
    print(f"ops.log(Tensor(2.0))={queue.get()}")
```

运行结果如下：

``` log
ops.log(Tensor(2.0))=0.6931472
```
