"""
verify_files.py -- confirm this folder holds exactly the verified final code.

    python verify_files.py

Every file is compared byte-for-byte (MD5) against MANIFEST.json, which was
written from the state that passed all smoke tests and evaluations.
"""
import hashlib, json, os, sys

manifest = json.load(open("MANIFEST.json"))
bad = []
for f, h in sorted(manifest.items()):
    if not os.path.exists(f):
        bad.append(f"MISSING  {f}")
    elif hashlib.md5(open(f, "rb").read()).hexdigest() != h:
        bad.append(f"CHANGED  {f}")
if bad:
    print("\n".join(bad))
    print(f"\n{len(bad)} file(s) do not match -- re-extract the final zip.")
    sys.exit(1)
print(f"All {len(manifest)} files match the verified final state.")
