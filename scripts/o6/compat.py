"""Apply the pybind11 #4893 alias workaround only to the isolated Torch 2.2.2 headers."""
from pathlib import Path
import sys
import torch

path = Path(torch.__file__).parent / "include/pybind11/cast.h"
if not path.resolve().is_relative_to(Path.cwd() / "boenv") or not torch.__version__.startswith("2.2.2+"):
    sys.exit("refusing non-isolated headers")
text = path.read_text()
old = "return caster.operator typename make_caster<T>::template cast_op_type<T>();"
new = "using result_t = typename make_caster<T>::template cast_op_type<T>;\n    return caster.operator result_t();"
if old in text:
    backup = path.with_suffix(".h.orig")
    if not backup.exists():
        backup.write_text(text)
    tmp = path.with_suffix(".h.tmp")
    tmp.write_text(text.replace(old, new))
    tmp.replace(path)
elif new not in text:
    sys.exit("unexpected cast.h")
