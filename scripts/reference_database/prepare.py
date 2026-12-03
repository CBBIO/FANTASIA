"""Download, verify and stage one reference dataset for loading into PIS."""

import argparse
import fcntl
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import tempfile

from attach_sequences import attach
from filter_gpa import stage


def verify(path: Path, entry: dict) -> None:
    if 'bytes' in entry and path.stat().st_size != entry['bytes']:
        raise ValueError(f'Unexpected size for {path}')
    method = 'sha256' if 'sha256' in entry else 'md5'
    with path.open('rb') as handle:
        actual = file_digest(handle, method).hexdigest()
    if actual != entry[method]:
        raise ValueError(f'{method} mismatch for {path}: {actual}')


def acquire(directory: Path, entry: dict) -> None:
    path = directory / entry['name']
    if path.exists():
        verify(path, entry)
        return
    partial = path.with_suffix(path.suffix + '.part')
    args = ['curl', '--fail', '--location', '--show-error', '--no-progress-meter',
            '--connect-timeout', '20', '--speed-time', '90', '--speed-limit', '8192',
            '--retry', '4', '--retry-delay', '4', '--continue-at', '-', '--output', str(partial)]
    if 'etag' in entry:
        args.extend(['--header', f"If-Match: {entry['etag']}"])
    subprocess.run([*args, '--', entry['url']], check=True)
    verify(partial, entry)
    partial.replace(path)


def prepare(release_file: Path, work_dir: Path, inputs: Path | None, download_only: bool) -> None:
    release = json.loads(release_file.read_text())
    work_dir.mkdir(parents=True, exist_ok=True)
    source = inputs if inputs is not None else work_dir / 'inputs'
    if inputs is None:
        source.mkdir(exist_ok=True)
    with (work_dir / '.prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for entry in release['inputs']:
            if inputs is None:
                acquire(source, entry)
            else:
                verify(source / entry['name'], entry)
        if download_only:
            return
        database = work_dir / 'staging.sqlite'
        if database.exists():
            raise FileExistsError(database)
        with tempfile.TemporaryDirectory(dir=work_dir) as pending:
            temporary = Path(pending) / database.name
            annotations = stage(source / release['gpa'], temporary, release['goa_date'],
                                source / release['eco_defaults'], source / release['eco_derived'],
                                source / release['ontology'])
            sequences = attach(temporary, [source / name for name in release['fastas']], release['uniprot_release'])
            (work_dir / 'input-manifest.json').write_text(json.dumps({
                'release': release, 'annotations': annotations, 'sequences': sequences,
            }, indent=2) + '\n')
            temporary.replace(database)
        print(database)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', type=Path, required=True)
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, help='Use verified local inputs without downloading')
    parser.add_argument('--download-only', action='store_true')
    args = parser.parse_args()
    prepare(args.release, args.work_dir, args.inputs, args.download_only)


if __name__ == '__main__':
    main()
