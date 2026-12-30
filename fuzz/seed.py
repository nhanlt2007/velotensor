"""Seed each signed input width at the 256-value block boundary plus a tail."""
from pathlib import Path

folder = Path(__file__).parent / "corpus" / "packed"
folder.mkdir(exist_ok=True, parents=True)
for i in range(4):
    (folder / f"seed{i}").write_bytes(bytes([i]) + bytes(range(256)) * (1 << i) + b"x")

pipeline = folder.parent / "pipeline"
pipeline.mkdir(exist_ok=True, parents=True)
for mode in (0, 1, 128, 131):
    (pipeline / f"mode{mode}").write_bytes(bytes([mode]) + bytes(range(256)) * 2 + b"x")
