"""Download pinned primary data bytes, no automatic model execution."""
import argparse
import hashlib
import os
from pathlib import Path
import tempfile
import urllib.request
from .banknote import SOURCE_SHA256,SOURCE_URL
from .evaluate import ContractError


def download(destination):
    dest=Path(destination)
    if dest.exists():
        if hashlib.sha256(dest.read_bytes()).hexdigest()!=SOURCE_SHA256:raise ContractError('existing data checksum mismatch')
        return dest
    dest.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.banknote-',dir=dest.parent);os.close(fd)
    try:
        with urllib.request.urlopen(SOURCE_URL,timeout=60) as response:
            raw=response.read(1_000_001)
        if len(raw)>1_000_000 or hashlib.sha256(raw).hexdigest()!=SOURCE_SHA256:raise ContractError('download size/checksum mismatch')
        Path(tmp).write_bytes(raw);os.link(tmp,dest)
    finally:Path(tmp).unlink(missing_ok=True)
    return dest

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('destination');a=p.parse_args();print(download(a.destination))
