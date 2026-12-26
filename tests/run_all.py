"""Rulează toate testele, fără să ai nevoie de pytest:

    python tests/run_all.py

(Merg și cu pytest:  python -m pytest tests)
"""
import importlib
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

MODULES = ["test_kinematics", "test_vision", "test_pipeline", "test_grbl"]


def main():
    passed, failed = 0, []
    t_start = time.perf_counter()
    for mod_name in MODULES:
        mod = importlib.import_module(mod_name)
        print(f"\n{mod_name}")
        for name, fn in vars(mod).items():
            if not (name.startswith("test_") and callable(fn)):
                continue
            t0 = time.perf_counter()
            try:
                fn()
            except Exception:  # noqa: BLE001 - vrem să raportăm orice eșec
                failed.append(f"{mod_name}.{name}")
                print(f"  ESUAT  {name}")
                traceback.print_exc()
            else:
                passed += 1
                print(f"  ok     {name}  ({time.perf_counter() - t0:.1f} s)")
    total = passed + len(failed)
    print(f"\n{passed}/{total} teste trecute in {time.perf_counter() - t_start:.0f} s")
    if failed:
        print("Esuate: " + ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
