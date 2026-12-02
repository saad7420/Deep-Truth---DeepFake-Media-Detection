"""Install the four pinned WavLM checkpoints. --check checks presence and length offline."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

BANK = Path(__file__).resolve().parents[1] / "checkpoints" / "audios_checkpoints"
BUCKET = "https://huggingface.co/buckets/saadi7420/deeptruth-audio-wavlm-bucket/resolve"
SIZE = 1263093627  # same WavLM-Large state-dict architecture for all four
CHUNK = 8 << 20


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(path, name, sha):
    from filelock import FileLock
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with FileLock(str(path) + ".lock"):
        if path.is_file() and path.stat().st_size == SIZE and checksum(path) == sha:
            print(f"{name} verified")
            return
        pos = tmp.stat().st_size if tmp.exists() else 0
        if pos > SIZE:
            tmp.unlink()
            pos = 0
        print(f"Fetching {name} from byte {pos}", flush=True)
        with tmp.open("ab") as stream:
            while pos < SIZE:
                end = min(SIZE, pos + CHUNK) - 1
                req = Request(f"{BUCKET}/{name}/model.pt?range={pos}",
                              headers={"Range": f"bytes={pos}-{end}"})
                for attempt in range(4):
                    try:
                        with urlopen(req, timeout=90) as response:
                            if response.headers.get("Content-Range") != f"bytes {pos}-{end}/{SIZE}":
                                raise OSError("Bucket did not return the requested byte range")
                            block = response.read(CHUNK + 1)
                        if len(block) != end-pos+1: raise OSError("Incomplete checkpoint range")
                        break
                    except (URLError, OSError) as exc:
                        if attempt == 3: raise RuntimeError(f"Cannot download {name} at byte {pos}") from exc
                        time.sleep(2**attempt)
                stream.write(block)
                pos += len(block)
        if checksum(tmp) != sha:
            tmp.unlink()
            raise ValueError(f"Unexpected SHA-256 for {name}")
        tmp.replace(path)
        print(f"{name} verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    dest = Path(os.environ.get("DEEPTRUTH_AUDIO_CHECKPOINTS", BANK))
    for name, sha in json.loads((BANK / "bank.json").read_text()).items():
        path = dest / name / "model.pt"
        if args.check:
            if not path.is_file() or path.stat().st_size != SIZE:
                raise SystemExit(f"Incomplete audio bank: {path}. Run python scripts/fetch_audio.py")
        else:
            fetch(path, name, sha)

if __name__ == "__main__":
    main()
