import mindspore as ms
from mindspore import Tensor, ops
import numpy as np
import gc


def small_allocator_test_case():
    """
    Perform a series of operation and returns the memory fragment.

    return:
        int: memory fragment size of this test case
    """
    t1 = Tensor(np.random.rand(1024, 1024, 1), ms.float32)
    transpose = ops.Transpose()
    transpose(t1, (0, 2, 1))

    t2 = Tensor(np.random.rand(1, 2), ms.float32)
    output_2 = transpose(t2, (1, 0))
    print(output_2)

    # force garbage collection to make sure t1 is released
    del t1
    gc.collect()

    t3 = Tensor(np.random.rand(1024, 1024, 3), ms.float32)
    t4 = Tensor(np.random.rand(1024, 1024, 3), ms.float32)
    add = ops.Add()
    output = add(t3, t4)
    print(output)

    memory_stats = ms.runtime.memory_stats()
    return memory_stats["total_reserved_memory"] - memory_stats["total_allocated_memory"]


if __name__ == '__main__':
    print(small_allocator_test_case())
