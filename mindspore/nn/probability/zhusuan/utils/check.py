from mindspore.ops.primitive import constexpr

@constexpr
def check_type(name, v, type_):
    if not isinstance(v, type_):
        raise TypeError("the variable "+ name + " should be an instance of " + str(type_))

@constexpr
def check_shape(name, v, target):
    if not (v == target):
        raise TypeError("the dimension of variable " + name + " should be " + str(target) + " instead of " + str(v))
