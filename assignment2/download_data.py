"""Download the two public datasets into data/ (skipped when the files already exist).

PhiUSIIL Phishing URL Dataset: UCI repository, id 967.
HDFS_v1: Loghub on Zenodo, record 8196385. The archive is 186 MB, but we need only three CSV
files from its preprocessed/ folder, so we read just those parts with HTTP range requests.
"""
import io
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
UCI_ZIP = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
HDFS_ZIP = "https://zenodo.org/records/8196385/files/HDFS_v1.zip?download=1"

URL_CSV = DATA / "phiusiil" / "PhiUSIIL_Phishing_URL_Dataset.csv"
HDFS_FILES = ["Event_traces.csv", "anomaly_label.csv", "HDFS.log_templates.csv"]


give_up_at = None      # optional time.monotonic() value after which no new request is sent


def fetch(url, headers=None, tries=5):
    """GET with retries: public data servers sometimes answer 5xx or time out. Returns (body, headers)."""
    for attempt in range(1, tries + 1):
        left = 60 if give_up_at is None else min(60, give_up_at - time.monotonic())
        if left <= 0:
            raise TimeoutError("the data server is too slow")
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=left) as r:
                return r.read(), r.headers
        except OSError as error:                 # HTTPError, URLError and timeouts are all OSError
            permanent = isinstance(error, urllib.error.HTTPError) and error.code < 500 and error.code != 429
            if permanent or attempt == tries:
                raise
            print(f"  {error}; retry {attempt} of {tries - 1} in {3 * attempt} s")
            time.sleep(3 * attempt)


class HttpFile(io.RawIOBase):
    """A read-only, seekable view of a remote file, so zipfile can open it without a full download."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        _, headers = fetch(url, {"Range": "bytes=0-0"})
        self.size = int(headers["Content-Range"].split("/")[1])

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
        data, _ = fetch(self.url, {"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)


def download_urls():
    if URL_CSV.exists():
        return
    print("downloading PhiUSIIL (15 MB) ...")
    URL_CSV.parent.mkdir(parents=True, exist_ok=True)
    body, _ = fetch(UCI_ZIP)
    zipfile.ZipFile(io.BytesIO(body)).extractall(URL_CSV.parent)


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
