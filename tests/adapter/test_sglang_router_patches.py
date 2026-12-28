import io
import json
from pathlib import Path
import subprocess
import tarfile

import pytest

from tools import prepare_sglang_router as subject


def archive(entries):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode='w:gz') as output:
        for name, kind in entries:
            item = tarfile.TarInfo(name)
            item.type = kind
            item.size = 1 if kind == tarfile.REGTYPE else 0
            item.linkname = '/tmp/forbidden' if kind == tarfile.SYMTYPE else ''
            output.addfile(item, io.BytesIO(b'x') if item.size else None)
    return stream.getvalue()


def test_patch_checksums_and_git_syntax():
    manifest = json.loads((subject.PATCHES / 'manifest.json').read_text())
    assert manifest['component'] == 'sglang-router'
    assert manifest['version'] == '0.3.2'
    assert manifest['source']['sha256'] == 'bdbea1d54cce879fb83d2885d01ee3c006f242d0adbbac806f2fb2b91a5fe73d'
    assert manifest['patches'][0]['before']['tests/request_field_preservation.rs'] is None
    assert manifest['patches'][0]['after']['tests/request_field_preservation.rs']
    for item in manifest['patches']:
        path = subject.PATCHES / item['file']
        assert subject.sha256(path.read_bytes()) == item['sha256']
        result = subprocess.run(['git', 'apply', '--numstat', str(path)],
            capture_output=True, text=True, check=True, timeout=10)
        changed = {line.split('\t')[-1] for line in result.stdout.splitlines()}
        assert changed == set(item['before']) == set(item['after'])


@pytest.mark.parametrize('name', ['/absolute', '../escape', 'root/../escape', 'root\\escape', ''])
def test_unsafe_paths_rejected(name):
    with pytest.raises(ValueError):
        subject.relative_path(name)


@pytest.mark.parametrize('name,kind', [('../escape', tarfile.REGTYPE),
    ('other/file', tarfile.REGTYPE), ('root/link', tarfile.SYMTYPE),
    ('root/link', tarfile.LNKTYPE), ('root/device', tarfile.CHRTYPE), ('root', tarfile.REGTYPE)])
def test_unsafe_archives_do_not_create_output(tmp_path, name, kind):
    output = tmp_path / 'output'
    with pytest.raises(ValueError):
        subject.extract_source(archive([(name, kind)]), output, 'root')
    assert not output.exists()


def test_duplicate_archive_entries_rejected(tmp_path):
    with pytest.raises(ValueError):
        subject.extract_source(archive([('root/file', tarfile.REGTYPE)] * 2), tmp_path / 'output', 'root')


def test_valid_archive_is_extracted_under_new_output(tmp_path):
    output = tmp_path / 'output'
    subject.extract_source(archive([('root/src/file', tarfile.REGTYPE)]), output, 'root')
    assert (output / 'src/file').read_bytes() == b'x'


def test_changed_and_unexpected_source_files_rejected(tmp_path):
    path = tmp_path / 'file'
    expected = subject.sha256(b'x')
    path.write_bytes(b'x')
    subject.verify_files(tmp_path, {'file': expected})
    with pytest.raises(ValueError):
        subject.verify_files(tmp_path, {'file': None})
    path.write_bytes(b'y')
    with pytest.raises(ValueError):
        subject.verify_files(tmp_path, {'file': expected})


def test_existing_output_is_never_modified(tmp_path):
    output = tmp_path / 'output'
    output.mkdir()
    marker = output / 'marker'
    marker.write_text('retained')
    with pytest.raises(ValueError, match='must not exist'):
        subject.prepare(tmp_path / 'absent.tar.gz', output)
    assert marker.read_text() == 'retained'


def test_reject_unpinned_sdist_without_creating_output(tmp_path):
    sdist = tmp_path / 'source.tar.gz'
    sdist.write_bytes(b'not the official sdist')
    output = tmp_path / 'output'
    with pytest.raises(ValueError, match='pinned'):
        subject.prepare(sdist, output)
    assert not output.exists()


def test_build_output_cannot_be_in_adapter_tree():
    with pytest.raises(ValueError, match='outside'):
        subject.prepare(Path('/absent.tar.gz'), subject.ROOT / 'never_create_router_source')


@pytest.fixture
def release(tmp_path, monkeypatch):
    patches = tmp_path / 'patches'
    patches.mkdir()
    raw = archive([('root/file', tarfile.REGTYPE)])
    sdist = tmp_path / 'source.tar.gz'
    sdist.write_bytes(raw)
    patch = b'--- a/file\n+++ b/file\n@@ -1 +1 @@\n-x\n\\ No newline at end of file\n+y\n\\ No newline at end of file\n'
    (patches / 'change.patch').write_bytes(patch)
    manifest = dict(component='test-router', version='0', source=dict(sha256=subject.sha256(raw), root='root'),
        patches=[dict(file='change.patch', sha256=subject.sha256(patch),
            before={'file': subject.sha256(b'x')}, after={'file': subject.sha256(b'y')})])
    (patches / 'manifest.json').write_text(json.dumps(manifest))
    monkeypatch.setattr(subject, 'PATCHES', patches)
    return sdist, patches, manifest


def test_prepare_applies_only_in_new_output_and_ignores_git_environment(tmp_path, monkeypatch, release):
    sdist, patches, manifest = release
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    monkeypatch.setenv('GIT_DIR', str(tmp_path / 'unrelated.git'))
    monkeypatch.setenv('GIT_WORK_TREE', str(tmp_path / 'unrelated'))
    output = tmp_path / 'output'
    original = sdist.read_bytes()
    record = subject.prepare(sdist, output)
    assert (output / 'file').read_bytes() == b'y'
    assert sdist.read_bytes() == original
    assert record['source_prepared']
    assert not record['native_built'] and not record['installed'] and not record['services_changed']


def test_corrupt_patch_refused_before_output_creation(tmp_path, release):
    sdist, patches, manifest = release
    (patches / 'change.patch').write_bytes(b'changed')
    with pytest.raises(ValueError, match='Patch checksum'):
        subject.prepare(sdist, tmp_path / 'output')
    assert not (tmp_path / 'output').exists()


def test_bad_baseline_keeps_failed_output_without_success_record(tmp_path, release):
    sdist, patches, manifest = release
    manifest['patches'][0]['before']['file'] = subject.sha256(b'wrong')
    (patches / 'manifest.json').write_text(json.dumps(manifest))
    output = tmp_path / 'output'
    with pytest.raises(ValueError, match='Source checksum'):
        subject.prepare(sdist, output)
    assert output.is_dir()
    assert not (output / 'hcu-router-preparation.json').exists()


def test_bad_candidate_hash_is_not_recorded_as_success(tmp_path, release):
    sdist, patches, manifest = release
    manifest['patches'][0]['after']['file'] = subject.sha256(b'wrong')
    (patches / 'manifest.json').write_text(json.dumps(manifest))
    output = tmp_path / 'output'
    with pytest.raises(ValueError, match='Source checksum'):
        subject.prepare(sdist, output)
    assert not (output / 'hcu-router-preparation.json').exists()


def test_archive_capacity_limit_precedes_output_creation(tmp_path, monkeypatch):
    monkeypatch.setattr(subject, 'MAX_SOURCE_BYTES', 0)
    with pytest.raises(ValueError, match='limits'):
        subject.extract_source(archive([('root/file', tarfile.REGTYPE)]), tmp_path / 'output', 'root')
    assert not (tmp_path / 'output').exists()


def test_router_patch_order_and_pd_regressions_are_preserved():
    manifest = json.loads((subject.PATCHES / 'manifest.json').read_text())
    assert [item['file'] for item in manifest['patches']] == [
        '0001-multimodal-fields.patch', '0002-pd-error-response.patch', '0003-dp-routing-fields.patch',
        '0004-pd-role-local-ranks.patch', '0005-pd-fail-fast-errors.patch']
    patch = (subject.PATCHES / manifest['patches'][1]['file']).read_text()
    assert manifest['patches'][1]['sha256'] == '9f46211ba220eaedb62c23cbb42984c204c84dfd469af99e4cbaff4d93bf4c16'
    assert 'async fn test_decode_error_response_json_and_status()' in patch
    assert 'async fn test_decode_error_response_plain_text()' in patch


def test_dp_routing_patch_preserves_only_explicit_worker_ranks():
    manifest = json.loads((subject.PATCHES / 'manifest.json').read_text())
    item = manifest['patches'][2]
    assert item['before'] == {
        'src/protocols/chat.rs': manifest['patches'][0]['after']['src/protocols/chat.rs'],
        'tests/dp_routing_preservation.rs': None}
    patch = (subject.PATCHES / item['file']).read_text()
    assert 'pub routed_dp_rank: Option<i32>' in patch
    assert 'pub disagg_prefill_dp_rank: Option<i32>' in patch
    assert '#[serde(flatten)]' not in patch
    for name in ('explicit_dp_ranks_survive_serialization', 'zero_dp_ranks_are_not_omitted',
            'absent_and_null_dp_ranks_are_not_added', 'independently_optional_dp_ranks_are_preserved',
            'malformed_dp_rank_types_are_rejected', 'unrelated_top_level_fields_remain_untrusted'):
        assert 'fn ' + name + '()' in patch


def test_pd_role_ranks_patch_chains_after_original_error_fix():
    manifest = json.loads((subject.PATCHES / 'manifest.json').read_text())
    item = manifest['patches'][3]
    assert item['before'] == manifest['patches'][1]['after']
    patch = (subject.PATCHES / item['file']).read_text()
    assert 'fn replace_routed_dp_rank(' in patch
    assert 'Self::replace_routed_dp_rank(&mut json_request, decode_rank)' in patch
    assert 'fn test_pd_body_ranks_are_role_local()' in patch
    assert '.get("disagg_prefill_dp_rank")' in patch


def test_pd_fail_fast_patch_chains_after_role_routing():
    manifest = json.loads((subject.PATCHES / 'manifest.json').read_text())
    item = manifest['patches'][4]
    assert item['before'] == manifest['patches'][3]['after']
    patch = (subject.PATCHES / item['file']).read_text()
    assert 'tokio::select!' in patch
    assert 'fn worker_error_response(' in patch
    assert 'format!("{worker}_{error_code}")' in patch
    assert 'async fn test_prefill_error_response_json_and_status()' in patch


def second_patch(patches, manifest):
    patch = b'--- a/file\n+++ b/file\n@@ -1 +1 @@\n-y\n\\ No newline at end of file\n+z\n\\ No newline at end of file\n'
    (patches / 'second.patch').write_bytes(patch)
    manifest['patches'].append(dict(file='second.patch', sha256=subject.sha256(patch),
        before={'file': subject.sha256(b'y')}, after={'file': subject.sha256(b'z')}))


def test_ordered_patch_chain_checks_each_intermediate_source(tmp_path, release):
    sdist, patches, manifest = release
    second_patch(patches, manifest)
    (patches / 'manifest.json').write_text(json.dumps(manifest))
    output = tmp_path / 'output'
    record = subject.prepare(sdist, output)
    assert (output / 'file').read_bytes() == b'z'
    assert record['patches'] == [item['sha256'] for item in manifest['patches']]


def test_reversed_patch_chain_fails_without_success_record(tmp_path, release):
    sdist, patches, manifest = release
    second_patch(patches, manifest)
    manifest['patches'].reverse()
    (patches / 'manifest.json').write_text(json.dumps(manifest))
    output = tmp_path / 'output'
    with pytest.raises(ValueError, match='Source checksum'):
        subject.prepare(sdist, output)
    assert (output / 'file').read_bytes() == b'x'
    assert not (output / 'hcu-router-preparation.json').exists()
