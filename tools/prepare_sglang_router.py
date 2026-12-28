import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import tarfile


ROOT = Path(__file__).resolve().parents[1]
PATCHES = ROOT / 'patches/sglang-router/0.3.2'
MAX_ARCHIVE_BYTES = 8 * 1024 * 1024
MAX_SOURCE_BYTES = 32 * 1024 * 1024


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def relative_path(name):
    path = PurePosixPath(name)
    if not path.parts or path.is_absolute() or '..' in path.parts or '\\' in name:
        raise ValueError('Unsafe source path: ' + name)
    return path


def verify_files(root, expected):
    for name, wanted in expected.items():
        path = root.joinpath(*relative_path(name).parts)
        if wanted is None:
            if path.exists() or path.is_symlink():
                raise ValueError('Expected absent source file: ' + name)
        elif not path.is_file() or path.is_symlink() or sha256(path.read_bytes()) != wanted:
            raise ValueError('Source checksum mismatch: ' + name)


def extract_source(raw, output, source_root):
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as archive:
        members = archive.getmembers()
        if len(members) > 4096 or sum(member.size for member in members) > MAX_SOURCE_BYTES:
            raise ValueError('Source archive exceeds extraction limits')
        seen = set()
        for member in members:
            path = relative_path(member.name)
            if path.parts[0] != source_root or not (member.isfile() or member.isdir()):
                raise ValueError('Unexpected source root or archive entry: ' + member.name)
            if member.isfile() and len(path.parts) < 2:
                raise ValueError('Source root must be a directory')
            if path in seen or member.size < 0 or member.size > MAX_ARCHIVE_BYTES:
                raise ValueError('Duplicate or oversized archive entry: ' + member.name)
            seen.add(path)
        output.mkdir()
        for member in members:
            parts = relative_path(member.name).parts[1:]
            target = output.joinpath(*parts)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('xb') as stream:
                    stream.write(archive.extractfile(member).read())
                target.chmod(member.mode & 0o777)


def prepare(sdist, output):
    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise ValueError('Output must not exist; never patch an installed source tree')
    resolved = output.resolve()
    if ROOT == resolved or ROOT in resolved.parents:
        raise ValueError('Build output must be outside the adapter source repository')
    manifest = json.loads((PATCHES / 'manifest.json').read_text())
    if sdist.stat().st_size > MAX_ARCHIVE_BYTES:
        raise ValueError('Source archive exceeds size limit')
    with sdist.open('rb') as stream:
        raw = stream.read(MAX_ARCHIVE_BYTES + 1)
    if len(raw) > MAX_ARCHIVE_BYTES or sha256(raw) != manifest['source']['sha256']:
        raise ValueError('Only the pinned unmodified Router sdist is accepted')
    patches = []
    for item in manifest['patches']:
        path = PATCHES.joinpath(*relative_path(item['file']).parts)
        patch = path.read_bytes()
        if sha256(patch) != item['sha256']:
            raise ValueError('Patch checksum mismatch: ' + item['file'])
        patches.append((item, path))
    extract_source(raw, output, manifest['source']['root'])
    environment = {key: value for key, value in os.environ.items() if not key.startswith('GIT_')}
    environment['GIT_CEILING_DIRECTORIES'] = str(output.parent.resolve())
    environment['GIT_CONFIG_NOSYSTEM'] = '1'
    environment['GIT_CONFIG_GLOBAL'] = os.devnull
    for item, path in patches:
        verify_files(output, item['before'])
        subprocess.run(['git', 'apply', '--check', '--whitespace=error', str(path)], cwd=str(output), env=environment,
            check=True, timeout=30)
        subprocess.run(['git', 'apply', '--whitespace=error', str(path)], cwd=str(output), env=environment,
            check=True, timeout=30)
        verify_files(output, item['after'])
    record = dict(component=manifest['component'], version=manifest['version'],
        source_sha256=manifest['source']['sha256'], patches=[item['sha256'] for item, path in patches],
        source_prepared=True, native_built=False, installed=False, services_changed=False)
    (output / 'hcu-router-preparation.json').write_text(json.dumps(record, indent=2) + '\n')
    return record


def main():
    parser = argparse.ArgumentParser(description='Prepare pinned Router sources outside the adapter tree; no build/install/start.')
    parser.add_argument('--sdist', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.sdist, args.output), indent=2))


if __name__ == '__main__':
    main()
