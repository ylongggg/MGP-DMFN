#!/usr/bin/python
# -*- coding:utf-8 -*-

from datasets.PU import PU
from datasets.PU1 import PU1
# 延迟导入KAIST数据集,因为它需要nptdms
# from datasets.KAIST1 import KAIST1
# from datasets.KAIST2 import KAIST2
from datasets.CWRU import CWRU
from datasets.SEU import SEU
from datasets.SEU1 import SEU1  # 单模态版本
from datasets.OTTAWA import OTTAWA
from datasets.OTTAWA1 import OTTAWA1
from datasets.HIT import HIT  # 哈工大航空发动机数据集-双模态
from datasets.HIT1 import HIT1  # 哈工大航空发动机数据集-单模态
from datasets.HUST import HUST  # 华中科技大学电机数据集-双模态
from datasets.HUST1 import HUST1  # 华中科技大学电机数据集-单模态

# 延迟导入函数

def get_KAIST2():
    """延迟导入KAIST2,避免在不需要时导入nptdms"""
    from datasets.KAIST2 import KAIST2
    return KAIST2

# 为了兼容性,也提供直接访问(会在首次访问时导入)


class _LazyKAIST2:
    _instance = None
    def __getattribute__(self, name):
        if name == '_instance':
            return object.__getattribute__(self, name)
        if _LazyKAIST2._instance is None:
            _LazyKAIST2._instance = get_KAIST2()
        return getattr(_LazyKAIST2._instance, name)
    def __call__(self, *args, **kwargs):
        if _LazyKAIST2._instance is None:
            _LazyKAIST2._instance = get_KAIST2()
        return _LazyKAIST2._instance(*args, **kwargs)


KAIST2 = _LazyKAIST2()