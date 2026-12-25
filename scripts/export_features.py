"""Writes data/features/<source>.npz, the part of the data that can be shared: numbers and hashes, no text.
Usage: python export_features.py <data folder>"""
import os, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, ROOT)
from weaver import corpus as C, longrca
if __name__ == "__main__":
    root, priv = sys.argv[1], os.path.join(ROOT, "data", "private")
    for s in (("captain", "magentic"), ("trail-gai",), ("trail-swe",), ("tau",)): C.write_features(C.load(root, s, priv))
    C.write_features(longrca.load(root, priv))
