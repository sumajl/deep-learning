"""Download the two public datasets into data/ (skipped when the files already exist).

PhiUSIIL Phishing URL Dataset: UCI repository, id 967.
HDFS_v1: Loghub on Zenodo, record 8196385. The archive is 186 MB, but we need only three CSV
files from its preprocessed/ folder, so we read just those parts with HTTP range requests.
"""
import io
import urllib.request
import zipfile
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
UCI_ZIP = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
HDFS_ZIP = "https://zenodo.org/records/8196385/files/HDFS_v1.zip?download=1"

URL_CSV = DATA / "phiusiil" / "PhiUSIIL_Phishing_URL_Dataset.csv"
HDFS_FILES = ["Event_traces.csv", "anomaly_label.csv", "HDFS.log_templates.csv"]


class HttpFile(io.RawIOBase):
    """A read-only, seekable view of a remote file, so zipfile can open it without a full download."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"})) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: 0, 1: self.pos, 2: self.size}[whence] + offset
        return self.pos

    def readinto(self, buffer):
        n = min(len(buffer), self.size - self.pos)
        if n <= 0:
            return 0
        rng = {"Range": f"bytes={self.pos}-{self.pos + n - 1}"}
        with urllib.request.urlopen(urllib.request.Request(self.url, headers=rng)) as r:
            data = r.read()
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)


def download_urls():
    if URL_CSV.exists():
        return
    print("downloading PhiUSIIL (15 MB) ...")
    URL_CSV.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(UCI_ZIP) as r:
        zipfile.ZipFile(io.BytesIO(r.read())).extractall(URL_CSV.parent)


def download_hdfs():
    target = DATA / "hdfs"
    missing = [name for name in HDFS_FILES if not (target / name).exists()]
    if not missing:
        return
    print("downloading HDFS_v1 files:", missing)
    target.mkdir(parents=True, exist_ok=True)
    remote = io.BufferedReader(HttpFile(HDFS_ZIP), buffer_size=4 * 1024 * 1024)
    with zipfile.ZipFile(remote) as z:
        for name in missing:
            member = next(m for m in z.namelist() if m.endswith("/" + name) or m == name)
            (target / name).write_bytes(z.read(member))  # zipfile checks the CRC of every file


def download_all():
    download_urls()
    download_hdfs()
    print("datasets ready in", DATA.name + "/")


if __name__ == "__main__":
    download_all()
