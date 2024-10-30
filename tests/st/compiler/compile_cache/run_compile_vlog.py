import mindspore as ms

@ms.jit
def func(x, y):
    return x + y

out = func(ms.Tensor([1]), ms.Tensor([2]))
print(out)
