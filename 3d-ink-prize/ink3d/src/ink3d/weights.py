"""Fetch and verify every weight file ink3d uses (about 1.6 GB downloaded once, pinned revisions, sha256 checked).

Cache folder: $INK3D_WEIGHTS, else ~/.cache/ink3d. Files already there with the right checksum are reused.
Sources and licenses: WEIGHTS.md next to the package.

The DINOvol backbone sits inside a 2.6 GB training checkpoint; only its 256 MB backbone part is read with HTTP range
requests (code from incrop-3d-ink fetch_weights.py, MIT). Nothing in that checkpoint is unpickled as code.
"""
from __future__ import annotations

import collections
import hashlib
import io
import os
import pickle
import struct
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import torch

HUB = "https://huggingface.co/"
FILES = {  # name: (url, sha256)
    "atlas-mini-h.safetensors": (
        HUB + "AlexSychovUN/atlas-mini-h-allowed/resolve/0a1df90a37f9c93fb75cebde00498dd961ba8b25/atlas-mini-h.safetensors",
        "d08057e3e56edddb9e074e906c6e3e8c666eb333bdb0698c87c338f118b91926",
    ),
    "argus-v3.pth": (
        HUB + "ruiconte/argus-v3/resolve/dc8eaad65adda3722a8c57d93fb5cb98811e845b/argus-v3.pth",
        "2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3",
    ),
    "m7/plans.json": (
        HUB + "scrollprize/surface_m7_nnunet/resolve/cd83ccf7e1d58b70bd9074a9a7e158cd2c894f20/plans.json",
        "5358b6973982815b727384d8ed3d6ef86db047c07ff00d85f8ae390f07c49fbc",
    ),
    "m7/fold_0/checkpoint_best.pth": (
        HUB + "scrollprize/surface_m7_nnunet/resolve/cd83ccf7e1d58b70bd9074a9a7e158cd2c894f20/fold_0/checkpoint_best.pth",
        "17465b77591b794638e671f1a9f79c4cf1e79821f302e6fc235e3725e5da7d7e",
    ),
}
BACKBONE = "dinovol_teacher_backbone.pt"
CHECKPOINT = (
    HUB + "scrollprize/g256_compassrope_qknorm_step_781000/resolve/"
    "b84d07080a77ae12a76df6bd3e5a46a6e302b0ae/g256_compass_qknorm_checkpoint_step_781000.pt"
)
BACKBONE_DIGEST = "e18b358fdefa82ac1940ced74c8487f281099f667bed4872d9105856e918f116"  # names, shapes, values
M7_SAFETENSORS = "m7/m7_network.safetensors"
DTYPES = {"FloatStorage": np.float32, "HalfStorage": np.float16, "LongStorage": np.int64, "BoolStorage": np.bool_}
MERGE_GAP = 200_000


def cache_dir() -> Path:
    return Path(os.environ.get("INK3D_WEIGHTS", Path.home() / ".cache" / "ink3d"))


def open_url(url, headers=None, tries=4):
    request = urllib.request.Request(url, headers={"User-Agent": "ink3d/1.0", **(headers or {})})
    for attempt in range(tries):
        try:
            return urllib.request.urlopen(request, timeout=120)
        except urllib.error.HTTPError as error:
            if error.code < 500 or attempt == tries - 1:
                raise
        except urllib.error.URLError:
            if attempt == tries - 1:
                raise
        time.sleep(2**attempt)


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch_file(url, path, expected):
    if path.is_file() and sha256(path) == expected:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    print(f"downloading {url}", flush=True)
    with open_url(url) as response, open(part, "wb") as f:
        while block := response.read(1 << 20):
            f.write(block)
    if sha256(part) != expected:
        part.unlink()
        raise SystemExit(f"{path.name}: checksum differs from the pinned file")
    os.replace(part, path)


class RemoteZip:
    """Reads single members of an uncompressed zip (a torch checkpoint) over HTTP range requests."""

    def __init__(self, url):
        self.url = url
        self.received = 0
        with open_url(url, {"Range": "bytes=0-0"}) as response:
            if response.status != 206:
                raise SystemExit("the server does not support range requests")
            self.size = int(response.headers["Content-Range"].split("/")[1])
        self.members = self._directory()

    def read(self, start, stop):
        with open_url(self.url, {"Range": f"bytes={start}-{stop - 1}"}) as response:
            if response.status != 206:
                raise SystemExit("the server ignored a range request")
            data = response.read()
        if len(data) != stop - start:
            raise SystemExit("a download was cut short; run again")
        self.received += len(data)
        return data

    def _directory(self):
        tail = self.read(self.size - 65536, self.size)
        end = tail.rfind(b"PK\x06\x06")
        if end < 0:
            raise SystemExit("unexpected checkpoint layout (no zip64 directory)")
        length, start = struct.unpack("<QQ", tail[end + 40 : end + 56])
        directory = self.read(start, start + length)
        members, pos = {}, 0
        while directory[pos : pos + 4] == b"PK\x01\x02":
            method = struct.unpack("<H", directory[pos + 10 : pos + 12])[0]
            packed, unpacked, n_name, n_extra, n_comment = struct.unpack("<IIHHH", directory[pos + 20 : pos + 34])
            offset = struct.unpack("<I", directory[pos + 42 : pos + 46])[0]
            name_end = pos + 46 + n_name
            name = directory[pos + 46 : name_end].decode()
            packed, offset = self._zip64(directory[name_end : name_end + n_extra], unpacked, packed, offset)
            if method != 0:
                raise SystemExit(f"unexpected checkpoint layout ({name} is compressed)")
            members[name] = (offset, packed)
            pos = name_end + n_extra + n_comment
        return members

    @staticmethod
    def _zip64(extra, unpacked, packed, offset):
        pos = 0
        while pos + 4 <= len(extra):
            kind, length = struct.unpack("<HH", extra[pos : pos + 4])
            if kind == 1:
                count = length // 8
                wide = list(struct.unpack(f"<{count}Q", extra[pos + 4 : pos + 4 + 8 * count]))
                if unpacked == 0xFFFFFFFF:
                    wide.pop(0)
                if packed == 0xFFFFFFFF:
                    packed = wide.pop(0)
                if offset == 0xFFFFFFFF:
                    offset = wide.pop(0)
            pos += 4 + length
        return packed, offset

    @staticmethod
    def data_start(header):
        if header[:4] != b"PK\x03\x04":
            raise SystemExit("unexpected checkpoint layout (no file header)")
        return 30 + sum(struct.unpack("<HH", header[26:30]))

    def member(self, name):
        offset, size = self.members[name]
        start = offset + self.data_start(self.read(offset, offset + 30))
        return self.read(start, start + size)

    def many(self, names):
        slack = 1024
        runs = []
        for name in sorted(names, key=lambda n: self.members[n][0]):
            offset, size = self.members[name]
            stop = min(offset + size + slack, self.size)
            if runs and offset - runs[-1][1] < MERGE_GAP:
                runs[-1][1] = stop
                runs[-1][2].append(name)
            else:
                runs.append([offset, stop, [name]])
        out = {}
        for start, stop, group in runs:
            data = self.read(start, stop)
            for name in group:
                offset, size = self.members[name]
                begin = offset - start + self.data_start(data[offset - start : offset - start + 30])
                out[name] = data[begin : begin + size]
                if len(out[name]) != size:
                    out[name] = self.member(name)
        return out


class _Ignored:
    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass


_Tensor = collections.namedtuple("_Tensor", "storage offset shape stride")


class _TensorIndex(pickle.Unpickler):
    """Reads the checkpoint's table of contents without running any code from it."""

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if name == "_rebuild_tensor_v2":
            return lambda storage, offset, shape, stride, *rest: _Tensor(storage, offset, shape, stride)
        if name == "_rebuild_parameter":
            return lambda data, *rest: data
        if module.startswith("torch") and name.endswith("Storage"):
            return name
        return _Ignored

    def persistent_load(self, pid):
        return pid[1:]


def digest(tensors):
    total = hashlib.sha256()
    for name in sorted(tensors):
        array = tensors[name].contiguous().numpy()
        total.update(f"{name} {array.dtype} {array.shape}".encode())
        total.update(array.tobytes())
    return total.hexdigest()


def fetch_backbone(path):
    if path.is_file() and digest(torch.load(path, weights_only=True)) == BACKBONE_DIGEST:
        return
    print(f"extracting the DINOvol backbone (256 MB) from {CHECKPOINT}", flush=True)
    archive = RemoteZip(CHECKPOINT)
    index = next(name for name in archive.members if name.endswith("/data.pkl"))
    folder = index.removesuffix("data.pkl") + "data/"
    contents = _TensorIndex(io.BytesIO(archive.member(index))).load()
    teacher = contents["method"]["state"]["teacher"]
    wanted = {n.removeprefix("backbone."): t for n, t in teacher.items() if n.startswith("backbone.")}
    storages = archive.many({folder + t.storage[1] for t in wanted.values()})
    tensors = {}
    for name, t in wanted.items():
        kind, key = t.storage[:2]
        flat = np.frombuffer(storages[folder + key], DTYPES[kind])[t.offset :]
        strides = [step * flat.itemsize for step in t.stride]
        tensors[name] = torch.from_numpy(np.lib.stride_tricks.as_strided(flat, t.shape, strides).copy())
    if digest(tensors) != BACKBONE_DIGEST:
        raise SystemExit("the extracted backbone differs from the pinned one")
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    torch.save(tensors, part)
    os.replace(part, path)


def m7_safetensors(folder: Path) -> Path:
    """m7 network weights as safetensors, extracted once from the sha256-pinned nnU-Net checkpoint."""
    from safetensors.torch import save_file

    st = folder / M7_SAFETENSORS
    if not st.is_file():
        ck = folder / "m7/fold_0/checkpoint_best.pth"
        if sha256(ck) != FILES["m7/fold_0/checkpoint_best.pth"][1]:
            raise SystemExit(f"{ck} does not match the pinned sha256")
        # nnU-Net checkpoints hold numpy/optimizer objects, so weights_only=False; the file hash is pinned above.
        sd = torch.load(ck, map_location="cpu", weights_only=False)["network_weights"]
        part = st.with_name(st.name + ".part")
        save_file({k: v.detach().clone().contiguous() for k, v in sd.items()}, str(part))
        os.replace(part, st)
    return st


def ensure_all() -> Path:
    """Download (if needed) and verify every file; returns the cache folder."""
    folder = cache_dir()
    folder.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in FILES.items():
        fetch_file(url, folder / name, expected)
    fetch_backbone(folder / BACKBONE)
    m7_safetensors(folder)
    return folder
