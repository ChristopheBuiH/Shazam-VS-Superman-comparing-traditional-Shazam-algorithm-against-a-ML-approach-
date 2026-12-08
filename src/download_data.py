"""Download and extract FMA-small, the FMA metadata and ESC-50 into data/.

Safe to re-run: finished datasets are skipped and partial downloads resume.
"""
import hashlib
import shutil
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# name: (url, sha1 published by the dataset authors or None, extracted folder)
DATASETS = {
    "fma_metadata": (
        "https://os.unil.cloud.switch.ch/fma/fma_metadata.zip",
        "f0df49ffe5f2a6008d7dc83c6915b31835dfe733",
        "fma_metadata",
    ),
    "fma_small": (
        "https://os.unil.cloud.switch.ch/fma/fma_small.zip",
        "ade154f733639d52e35e32f5593efe5be76c6d70",
        "fma_small",
    ),
    "esc50": (
        "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip",
        None,
        "ESC-50-master",
    ),
}
CHUNK_SIZE = 1024 * 1024


def download(url, destination):
    """Download url to destination, resuming from a .part file if there is one."""
    partial = destination.with_name(destination.name + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    try:
        response = urllib.request.urlopen(urllib.request.Request(url, headers=headers))
    except urllib.error.HTTPError as error:
        if error.code != 416:  # 416: the .part file is already complete
            raise
    else:
        with response:
            # A server that ignores Range sends the whole file again.
            mode = "ab" if response.status == 206 else "wb"
            written = offset if mode == "ab" else 0
            total = written + int(response.headers.get("Content-Length", 0))
            next_report = written + 500 * CHUNK_SIZE
            with open(partial, mode) as file:
                while chunk := response.read(CHUNK_SIZE):
                    file.write(chunk)
                    written += len(chunk)
                    if written >= next_report:
                        print(f"  {written / 2**30:.2f} / {total / 2**30:.2f} GiB", flush=True)
                        next_report = written + 500 * CHUNK_SIZE
    partial.replace(destination)


def sha1_of(path):
    digest = hashlib.sha1()
    with open(path, "rb") as file:
        while chunk := file.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    DATA_DIR.mkdir(exist_ok=True)
    for name, (url, expected_sha1, folder) in DATASETS.items():
        if (DATA_DIR / folder).is_dir():
            print(f"{name}: already extracted, skipping", flush=True)
            continue

        archive = DATA_DIR / f"{name}.zip"
        if not archive.exists():
            print(f"{name}: downloading {url}", flush=True)
            download(url, archive)

        actual_sha1 = sha1_of(archive)
        if expected_sha1 and actual_sha1 != expected_sha1:
            raise RuntimeError(
                f"{name}: checksum mismatch ({actual_sha1}, expected {expected_sha1}). "
                f"Delete {archive} and run again."
            )
        print(f"{name}: sha1 {actual_sha1}", flush=True)

        # Extract next to the final folder, then rename, so that an interrupted
        # extraction is never mistaken for a finished dataset.
        temporary = DATA_DIR / f"{name}.extracting"
        if temporary.exists():
            shutil.rmtree(temporary)
        print(f"{name}: extracting", flush=True)
        with zipfile.ZipFile(archive) as zip_file:
            zip_file.extractall(temporary)
        (temporary / folder).replace(DATA_DIR / folder)
        shutil.rmtree(temporary)
        archive.unlink()
        print(f"{name}: done", flush=True)


if __name__ == "__main__":
    main()
