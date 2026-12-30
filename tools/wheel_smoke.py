"""Exercise the installed Linux wheel without a source tree on sys.path."""
import os

import numpy as np
import velotensor as vt


if os.confstr("CS_GNU_LIBC_VERSION") != "glibc 2.28":
    raise RuntimeError("expected the manylinux 2.28 baseline")
x = np.arange(65537, dtype=np.int64)
frame = vt.DataFrame.from_batches([{"v": x}])
if frame["v"].sum() != int(x.sum()) or frame["v"].recompute_exact() != int(x.sum()):
    raise RuntimeError("incorrect integer reduction")
np.testing.assert_array_equal((vt.array(x.astype(float)) * 2 + 1).eval(), x * 2 + 1)
print("glibc 2.28 wheel smoke passed", np.__version__, vt._core.__file__)
