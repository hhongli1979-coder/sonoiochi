from ..primitive import Primitive
from ..primitive import constexpr

primitive_cache = {}


@constexpr
def _raise_value_error(info, param=None):
    """Constexpr for raise_value_error."""
    if param is None:
        raise ValueError(info)
    raise ValueError(info + f"{param}")


def create_primitive(prim_class: Primitive, *args, **kwargs) -> Primitive:
    global primitive_cache
    key = (prim_class.__name__, *args)
    if kwargs:
        for attr in kwargs:
            attr_value = kwargs[attr]
            key += (attr + ":" + str(attr_value),)
    if key in primitive_cache:
        # print("found: key=", key)
        return primitive_cache[key]
    else:
        # print("not found: key=", key)
        if not args and kwargs:
            prim = Primitive(prim_class.__name__)
            for attr in kwargs:
                attr_value = kwargs[attr]
                prim.add_prim_attr(attr, attr_value)
        else:
            prim = Primitive.__new__(prim_class, *args, **kwargs)
        primitive_cache[key] = prim
        return prim


@constexpr
def get_primitive_by_key(key: tuple) -> Primitive:
    global primitive_cache
    if key in primitive_cache:
        return primitive_cache[key]
    else:
        if not key:
            _raise_value_error("The key can not be empty.")
        _raise_value_error("For '{}', Can not found this key: {}".format(key[0], key))


@constexpr
def has_primitive_cache(key: tuple) -> bool:
    global primitive_cache
    return key in primitive_cache
