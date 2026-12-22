"""Python 3.13 uyumluluk shim'i.

`zemberek-python` paketi, Python 3.13'te kaldırılan `typing.io` modülünü
kullanıyor. Bu modülü zemberek import edilmeden ÖNCE içeri aktarmak sorunu çözer:

    import zemberek_compat  # noqa
    from zemberek import TurkishMorphology
"""
import sys
import types
import io
import warnings

if "typing.io" not in sys.modules:
    _m = types.ModuleType("typing.io")
    _m.IO = io.IOBase
    _m.TextIO = io.TextIOBase
    _m.BinaryIO = io.RawIOBase
    sys.modules["typing.io"] = _m
    import typing
    typing.io = _m

warnings.filterwarnings("ignore", category=UserWarning)
