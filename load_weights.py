"""Convert the RoBERTa-base weights bundled in spaCy's en_core_web_trf (msgpack + torch zip)
into a NumPy .npz file and a tokenizer JSON, without needing PyTorch installed."""
import io, json, os, pickle, sys, zipfile
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "ext", "msgpack-python"))
os.environ["MSGPACK_PUREPYTHON"] = "1"
import msgpack  # noqa: E402

W = os.path.join(os.path.dirname(__file__), "weights")

DTYPES = {"FloatStorage": np.float32, "HalfStorage": np.float16, "LongStorage": np.int64,
          "IntStorage": np.int32, "BoolStorage": np.bool_, "BFloat16Storage": None}


class _Storage:
    def __init__(self, name):
        self.name = name


def _rebuild_tensor_v2(storage, offset, size, stride, *args):
    arr = storage
    if len(size) == 0:
        return arr[offset].copy()
    itemsize = arr.itemsize
    return np.lib.stride_tricks.as_strided(arr[offset:], shape=tuple(size),
                                           strides=tuple(s * itemsize for s in stride)).copy()


class TorchUnpickler(pickle.Unpickler):
    def __init__(self, f, zf, prefix):
        super().__init__(f)
        self.zf, self.prefix = zf, prefix

    def find_class(self, module, name):
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor_v2
        if module == "torch" and name in DTYPES:
            return _Storage(name)
        if module == "collections" and name == "OrderedDict":
            import collections
            return collections.OrderedDict
        if module == "torch._utils" and name == "_rebuild_parameter":
            return lambda data, requires_grad, hooks: data
        raise pickle.UnpicklingError(f"blocked: {module}.{name}")

    def persistent_load(self, pid):
        _, storage_type, key, location, numel = pid
        dt = DTYPES[storage_type.name]
        raw = self.zf.read(f"{self.prefix}/data/{key}")
        return np.frombuffer(raw, dtype=dt)


def main():
    d = msgpack.unpackb(open(os.path.join(W, "model.msg"), "rb").read(), raw=False, strict_map_key=False)
    shim = msgpack.unpackb(d["shims"][6][0], raw=False, strict_map_key=False)
    print("shim keys:", list(shim.keys()))
    cfg = shim.get("config")
    print("config:", cfg if not isinstance(cfg, bytes) else cfg[:400])
    state_bytes = [v for k, v in shim.items() if k != "config"][0]
    zf = zipfile.ZipFile(io.BytesIO(state_bytes))
    pkl = [n for n in zf.namelist() if n.endswith("data.pkl")][0]
    prefix = pkl.rsplit("/", 1)[0]
    state = TorchUnpickler(io.BytesIO(zf.read(pkl)), zf, prefix).load()
    arrays = {k: np.asarray(v, dtype=np.float32) for k, v in state.items()}
    for k, v in list(arrays.items())[:40]:
        print(k, v.shape)
    print("n params:", sum(v.size for v in arrays.values()), "n tensors:", len(arrays))
    np.savez(os.path.join(W, "roberta_base.npz"), **arrays)

    bpe = msgpack.unpackb(d["attrs"][3]["byte_bpe_processor"], raw=False, strict_map_key=False)
    print("bpe keys:", list(bpe.keys()), {k: len(v) for k, v in bpe.items()})
    json.dump({"merges": bpe["merges"], "vocab": bpe["vocab"]}, open(os.path.join(W, "bpe.json"), "w"))


if __name__ == "__main__":
    main()
