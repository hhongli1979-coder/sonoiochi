import mindspore as ms
ms.context.set_context(save_graphs=True, save_graphs_path="./graph_ir")

def test_for_not_expand1():
    @ms.jit
    def for_not_expand1(shape1, shape2):
        shape_out = ms.mutable([], True)
        r_shape1 = shape1[:-2]
        r_shape2 = shape2[:-2]
        max_len = max(len(r_shape1), len(r_shape2))
        for i in range(max_len):
            items = [1, ]
            max_size = max(items)
            shape_out.append(max_size)
        return tuple(shape_out)

    shape1 = ms.mutable((1, 2))
    shape2 = ms.mutable((3, 4, 5))
    for_not_expand1(shape1, shape2)