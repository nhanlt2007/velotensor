"""Verify a shared output buffer and compare reductions with math.fsum."""
import gc
import math
import platform

import numpy as np
import pyarrow as pa
import torch
import velotensor as vt

print(f"{platform.system()} {platform.machine()} Python {platform.python_version()}")
print(f"NumPy {np.__version__} PyTorch {torch.__version__} PyArrow {pa.__version__}")
a = np.tile([1e16, 1., -1e16], 1_000_000)
x = vt.array(a)
ref = math.fsum(a)
fast = x.sum(high_precision=False)
precise = x.sum(high_precision=True)
print(f"n={len(a)} math.fsum={ref} ordinary={fast} compensated={precise}")
assert precise == ref
v = vt.array([1e16, 1e16+2.])
print(f"population variance: Welford={v.var(high_precision=False)} corrected={v.var(high_precision=True)}")
assert v.var(high_precision=True) == 1
y = (x * 2).eval()
z = vt.from_numpy(y)
t = z.to_torch()
arrow = z.to_arrow()
views = [y.ctypes.data, t.data_ptr(), arrow.buffers()[1].address,
         vt.from_arrow(arrow).to_numpy().ctypes.data,
         vt.from_torch(t).to_numpy().ctypes.data,
         np.from_dlpack(z).ctypes.data]
assert len(set(views)) == 1
print(f"shared buffer: {y.nbytes} bytes, {len(views)} matching addresses")
del z, y
gc.collect()
assert t[1].item() == arrow[1].as_py() == 2.
print("owner lifetime check passed")
