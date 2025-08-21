import sys
import importlib
from types import ModuleType
from mindspore import ops
import importlib.abc
import importlib.util

# 全局注册表：记录需要装饰的自定义算子模块
CUSTOM_OP_MODULES = {"my_custom_ops", "another_custom_ops"}

def create_custom_prim(op_name, op_func):
    """Create a primitive class for custom op"""
    def __init__(self, op_func):
        super(self.__class__, self).__init__(op_name)
        self.custom_op_func = op_func

    def __call__(self, *args, **kwargs):
        return self.custom_op_func(*args, **kwargs)

    # 创建动态类
    dynamic_class = type(
        f"Custom_{op_name}",
        (ops.Primitive,),
        {
            "__init__": __init__,
            "__call__": __call__,
        }
    )
    return dynamic_class(op_func)

class CustomOpModuleWrapper(ModuleType):
    """自定义模块包装器，在访问操作符时自动创建原语"""
    def __init__(self, module):
        super().__init__(module.__name__)
        self._module = module
        self._prim_cache = {}  # 缓存已创建的原语

    def __getattr__(self, name):
        # 特殊属性直接转发
        if name in {'__file__', '__path__', '__package__', '__loader__', '__spec__'}:
            return getattr(self._module, name)

        # 已缓存的原语直接返回
        if name in self._prim_cache:
            return self._prim_cache[name]

        try:
            # 从原始模块获取属性
            attr = getattr(self._module, name)

            # 如果是可调用函数，创建原语并缓存
            if callable(attr):
                prim = create_custom_prim(name, attr)
                self._prim_cache[name] = prim
                return prim

            # 非可调用对象直接返回
            return attr

        except AttributeError:
            # 原始模块没有该属性
            raise AttributeError(
                f"module '{self.__name__}' has no attribute '{name}'")

    def __dir__(self):
        """确保自动补全功能正常工作"""
        return dir(self._module)

class CustomOpFinder(importlib.abc.MetaPathFinder):
    """导入钩子：拦截并包装自定义算子模块"""
    def __init__(self):
        self._processed = set()
        self._active = False  # 防止重入的锁

    def find_spec(self, fullname, path, target=None):
        # 跳过不需要处理的模块
        if fullname not in CUSTOM_OP_MODULES or fullname in self._processed:
            return None

        if self._active:
            return None

        self._active = True
        try:
            # 临时禁用当前查找器
            original_meta_path = sys.meta_path[:]
            if self in original_meta_path:
                sys.meta_path = [f for f in original_meta_path if f is not self]

            # 查找原始模块规范
            spec = importlib.util.find_spec(fullname, path)
            if spec is None:
                return None

            # 标记为已处理，避免递归
            self._processed.add(fullname)

            # 创建自定义加载器
            return importlib.util.spec_from_loader(
                fullname,
                CustomOpLoader(spec.loader, fullname),
                origin=spec.origin,
                is_package=spec.submodule_search_locations is not None
            )
        finally:
            # 恢复原始meta_path
            sys.meta_path = original_meta_path
            self._active = False


class CustomOpLoader(importlib.abc.Loader):
    """自定义加载器：用包装器替换原始模块"""
    def __init__(self, loader, module_name):
        self.loader = loader
        self.module_name = module_name

    def create_module(self, spec):
        # 使用原始加载器创建模块
        return self.loader.create_module(spec) if hasattr(self.loader, 'create_module') else None

    def exec_module(self, module):
        # 执行原始模块加载
        self.loader.exec_module(module)

        # 创建包装器并替换 sys.modules 中的模块
        wrapped = CustomOpModuleWrapper(module)
        sys.modules[self.module_name] = wrapped

        # 如果模块是包，设置 __path__
        if hasattr(module, '__path__'):
            wrapped.__path__ = module.__path__

# 注册导入钩子（仅在未注册时注册）
if not any(isinstance(finder, CustomOpFinder) for finder in sys.meta_path):
    sys.meta_path.insert(0, CustomOpFinder())