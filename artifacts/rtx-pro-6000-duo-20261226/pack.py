"""Stream the finished GPU run to a tar archive, grouping similar outputs."""
import csv
import gzip
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def add(archive, path, data):
    entry = tarfile.TarInfo(str(path))
    entry.size = len(data)
    archive.addfile(entry, io.BytesIO(data))


def main():
    rows = list(csv.DictReader(Path('runs.csv').open()))
    run_paths = sorted({Path(row['path']) for row in rows})
    assert len(run_paths) == json.loads(Path('progress.json').read_text())['completed']
    outputs = {}
    with tarfile.open(fileobj=sys.stdout.buffer, mode='w|') as archive:
        for folder in run_paths:
            done = (folder / 'DONE').read_bytes()
            add(archive, folder / 'DONE', done)
            for filename, digest in json.loads(done)['files'].items():
                path = folder / filename
                data = path.read_bytes()
                if sha(data) != digest:
                    raise ValueError(path)
                if not filename.endswith('.jsonl.gz'):
                    add(archive, path, data)
        for row in sorted(rows, key=lambda r: (r['tokens_hash'], r['path'])):
            path = Path(row['path']) / (row['mode'] + '.jsonl.gz')
            with gzip.open(path) as f:
                raw = f.read()
                outputs[str(path)] = dict(mtime=f.mtime, sha256=sha(raw))
            add(archive, path.with_suffix(''), raw)
        add(archive, 'outputs.json', json.dumps(outputs, sort_keys=True).encode())


if __name__ == '__main__':
    main()
