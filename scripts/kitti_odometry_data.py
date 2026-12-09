"""Bounded KITTI acquisition: direct by default, explicit job-scoped proxy opt-in.

Run archive handling with python -I, from a trusted directory outside the data.
The config and tool live separately from each downloaded archive and subset.
"""
import argparse
import ctypes
import errno
import fcntl
import hashlib
import ipaddress
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import signal
import stat
import subprocess
import tempfile
import time
from urllib.parse import urlparse
import uuid
import zipfile
import zlib


UNPROXY = r'''set -euo pipefail
unproxy() {
  local v
  while IFS= read -r v; do
    case "$v" in *_proxy|*_PROXY) unset "$v";; esac
  done < <(compgen -v)
}
unproxy
export no_proxy='*' NO_PROXY='*'
exec "$@"
'''

# The value remains in the child environment, never in command arguments. Save
# only the validated lowercase HTTPS proxy, clear all ambient proxy/bypass
# variables, and do not read shell startup files or modify the parent's shell.
APPROVED_PROXY = r'''set -euo pipefail
kitti_proxy_url="${https_proxy:?Approved HTTPS proxy is required}"
while IFS= read -r v; do
  case "$v" in *_proxy|*_PROXY) unset "$v";; esac
done < <(compgen -v)
export https_proxy="$kitti_proxy_url"
unset kitti_proxy_url
exec "$@"
'''


def _transport_mode(environment):
    mode = environment.get('KITTI_TRANSPORT', 'direct')
    if mode not in ('direct', 'proxy'):
        raise ValueError('Unknown KITTI transport mode')
    return mode


def _valid_proxy_host(host):
    if not host or len(host) > 253:
        return False
    try:
        ipaddress.ip_address(host)
        return '%' not in host
    except ValueError:
        pass
    if ':' in host or re.fullmatch('[0-9.]+', host):
        return False
    domain = host[:-1] if host.endswith('.') else host
    return all(re.fullmatch(r'[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?', label)
               for label in domain.split('.'))


def _approved_https_proxy(environment):
    value = environment.get('https_proxy')
    valid = (isinstance(value, str) and 0 < len(value) <= 2048 and value.isascii()
             and not any(ord(char) <= 32 or ord(char) == 127 for char in value)
             and not any(char in value for char in '@?#'))
    if valid:
        try:
            parsed = urlparse(value)
            host, port = parsed.hostname, parsed.port
            valid = (parsed.scheme in ('http', 'https', 'socks4', 'socks4a', 'socks5', 'socks5h')
                     and parsed.username is None and parsed.password is None
                     and parsed.path in ('', '/') and not parsed.params
                     and not parsed.query and not parsed.fragment
                     and _valid_proxy_host(host) and port is not None and 1 <= port <= 65535)
        except (TypeError, ValueError, UnicodeError):
            valid = False
    # Raise outside the parser's except block: neither text nor exception chains
    # may expose the supplied proxy URL (which could contain rejected credentials).
    if not valid:
        raise ValueError('Invalid approved HTTPS proxy configuration')
    return value


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def config_digest(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def atomic_json(path, value, replace=True):
    path = Path(path)
    temporary = path.with_name('.' + path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temporary.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    if replace:
        os.replace(temporary, path)
    else:
        os.link(temporary, path)
        temporary.unlink()


def atomic_directory(source, destination):
    """Linux no-replace publication, including empty-directory/symlink refusal."""
    source, destination = Path(source), Path(destination)
    if source.is_symlink() or not source.is_dir():
        raise ValueError('Publication source must be a real directory')
    library = ctypes.CDLL(None, use_errno=True)
    rename = getattr(library, 'renameat2', None)
    if rename is None:
        raise OSError(errno.ENOSYS, 'Atomic no-replace publication unavailable')
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(source), -100, os.fsencode(destination), 1):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(destination))


def allocated(paths):
    total, seen = 0, set()
    for root in map(Path, paths):
        candidates = [root]
        if root.is_dir() and not root.is_symlink():
            for base, directories, files in os.walk(root, followlinks=False):
                candidates.extend(Path(base) / name for name in directories + files)
        for path in candidates:
            try:
                info = path.lstat()
            except FileNotFoundError:
                continue
            identity = (info.st_dev, info.st_ino)
            if identity not in seen:
                total += info.st_blocks * 512
                seen.add(identity)
    return total


def capacity(root, budget, remote=True, needed=0, extra_roots=()):
    prefix = 'remote' if remote else 'local'
    used = allocated([root, *extra_roots])
    free = shutil.disk_usage(root).free
    if used + needed > budget[prefix + '_owned_bytes']:
        raise RuntimeError('Owned storage cap exceeded')
    if free - needed < budget[prefix + '_minimum_free_bytes']:
        raise RuntimeError('Filesystem free-space floor exceeded')
    return dict(allocated=used, free=free)


def curl_command(arguments, cacert=None, resolve=None):
    mode = _transport_mode(os.environ)
    if mode == 'proxy':
        _approved_https_proxy(os.environ)
    curl = shutil.which('curl')
    if not curl:
        raise FileNotFoundError('curl is required')
    flags = ['-q']
    flags += ['--noproxy', ''] if mode == 'proxy' else ['--proxy', '', '--noproxy', '*']
    flags += ['--proto', '=https', '--proto-redir', '=https', '--fail', '--location', '--max-redirs', '3',
              '--silent', '--show-error', '--connect-timeout', '15', '--retry', '0']
    if cacert:
        flags += ['--cacert', str(cacert)]
    if resolve:
        flags += ['--resolve', resolve]
    wrapper = APPROVED_PROXY if mode == 'proxy' else UNPROXY
    return ['bash', '--noprofile', '--norc', '-c', wrapper, 'kitti-curl', curl, *flags, *arguments]


def curl_environment():
    env = dict(os.environ)
    mode = _transport_mode(env)
    proxy = _approved_https_proxy(env) if mode == 'proxy' else None
    env.pop('BASH_ENV', None)
    env.pop('ENV', None)
    if mode == 'proxy':
        env = {key: value for key, value in env.items() if not key.endswith(('_proxy', '_PROXY'))}
        env['https_proxy'] = proxy
    return env


def headers(text):
    blocks = re.split(r'\r?\n\r?\n', text.strip())
    blocks = [block for block in blocks if block.startswith('HTTP/')]
    if not blocks:
        raise ValueError('Missing HTTP status')
    lines = blocks[-1].splitlines()
    result = {'status': int(lines[0].split()[1])}
    for line in lines[1:]:
        key, separator, value = line.partition(':')
        if separator:
            key, value = key.lower().strip(), value.strip()
            if key in result:
                raise ValueError('Duplicate HTTP header: ' + key)
            result[key] = value
    return result


def check_head(actual, expected):
    etag = actual.get('etag', '')
    if not re.fullmatch(r'"[A-Za-z0-9._-]+"', etag):
        raise ValueError('A strong, bounded ETag is required')
    if actual['status'] != 200 or int(actual.get('content-length', -1)) != expected['bytes']:
        raise ValueError('Source HTTP status or length changed')
    if etag.strip('"') != expected['etag']:
        raise ValueError('Source ETag changed')


def check_get(actual, expected, offset):
    etag = actual.get('etag', '')
    if not re.fullmatch(r'"[A-Za-z0-9._-]+"', etag) or etag.strip('"') != expected['etag']:
        raise ValueError('GET requires the registered strong ETag')
    if offset:
        wanted = f"bytes {offset}-{expected['bytes'] - 1}/{expected['bytes']}"
        if actual['status'] != 206 or actual.get('content-range') != wanted:
            raise ValueError('Resume status/range mismatch')
    elif actual['status'] != 200:
        raise ValueError('Initial GET must return 200')
    if int(actual.get('content-length', -1)) != expected['bytes'] - offset:
        raise ValueError('GET length mismatch')


def source_head(expected, *, cacert=None, resolve=None):
    if urlparse(expected['url']).scheme != 'https':
        raise ValueError('Production sources must use HTTPS')
    result = subprocess.run(curl_command(['--head', '--max-time', '40', expected['url']],
                                        cacert, resolve), env=curl_environment(),
                            capture_output=True, timeout=45, check=True)
    if len(result.stdout) > 65536:
        raise ValueError('Oversized response headers')
    actual = headers(result.stdout.decode('iso-8859-1'))
    check_head(actual, expected)
    return actual


def process_identity(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19]
    except FileNotFoundError:
        return None


def stop_owned(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)


class AcquisitionInterrupted(KeyboardInterrupt):
    """Cancellation must not be swallowed by selectors' InterruptedError handling."""


def interrupted(signum, frame):
    raise AcquisitionInterrupted(f'Owned acquisition interrupted by signal {signum}')


def fetch_archive(root, config, name, *, cacert=None, resolve=None):
    folder = Path(root) / 'incoming' / name
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / '.fetch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _fetch_archive_locked(root, config, name, cacert=cacert, resolve=resolve)


def _fetch_archive_locked(root, config, name, *, cacert=None, resolve=None):
    root = Path(root)
    expected = config['archives'][name]
    digest = config_digest(config)
    budget = config['budget']
    folder = root / 'incoming' / name
    state_path = folder / 'state.json'
    partial, final = folder / 'archive.zip.part', folder / 'archive.zip'
    state = (json.loads(state_path.read_text()) if state_path.exists() else
             dict(schema='cv.kitti_download.v1', config_sha256=digest, source=expected,
                  started_unix=time.time(), deadline_unix=time.time() + budget['stage_seconds'],
                  attempts=[]))
    if state['config_sha256'] != digest or state['source'] != expected:
        raise ValueError('Download state/config/source mismatch')
    if not state_path.exists() and (partial.exists() or final.exists()):
        raise ValueError('Refusing an unowned existing archive')
    for entry in state['attempts']:
        if entry.get('status') == 'running':
            pid = entry.get('pid')
            recorded_start = entry.get('process_start')
            if pid and recorded_start is not None and process_identity(pid) == recorded_start:
                raise RuntimeError('An owned curl is still alive; refusing a second writer')
            entry['status'] = 'interrupted'
    atomic_json(state_path, state)
    actual = source_head(expected, cacert=cacert, resolve=resolve)
    state['head'] = actual
    atomic_json(state_path, state)
    if final.exists():
        if final.is_symlink() or final.stat().st_size != expected['bytes'] or sha256(final) != state.get('sha256'):
            raise ValueError('Completed archive integrity failure')
        if partial.exists():
            if partial.is_symlink() or not os.path.samefile(partial, final):
                raise ValueError('Unexpected partial beside published archive')
            partial.unlink()
        state['complete'] = True
        atomic_json(state_path, state)
        return state
    if name == 'color':
        gate = json.loads((root / 'source_conventions.json').read_text())
        validate_conventions(gate, config)
    if partial.is_symlink():
        raise ValueError('Partial archive is a symlink')
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > expected['bytes']:
        raise ValueError('Partial is longer than registered source')
    capacity(root, budget, needed=expected['bytes'] - offset)
    while offset < expected['bytes']:
        remaining = state['deadline_unix'] - time.time()
        if remaining <= 0 or len(state['attempts']) >= budget['max_attempts']:
            raise TimeoutError('Shared download deadline/attempt budget exhausted')
        source_head(expected, cacert=cacert, resolve=resolve)
        index = len(state['attempts'])
        head_path = folder / f'headers_{index}.txt'
        error_path = folder / f'curl_{index}.log'
        arguments = ['--max-time', str(max(1, int(remaining))), '--speed-limit', '1024',
                     '--speed-time', '180', '--max-filesize', str(expected['bytes']),
                     '--header', f"If-Match: \"{expected['etag']}\"", '--dump-header', str(head_path),
                     '--output', str(partial)]
        if offset:
            arguments += ['--continue-at', str(offset)]
        arguments += [expected['url']]
        entry = dict(offset=offset, started_unix=time.time(), status='running')
        state['attempts'].append(entry)
        atomic_json(state_path, state)
        with error_path.open('xb') as errors:
            process = subprocess.Popen(curl_command(arguments, cacert, resolve),
                                       env=curl_environment(), stdout=subprocess.DEVNULL,
                                       stderr=errors, start_new_session=True)
            entry.update(pid=process.pid, process_start=process_identity(process.pid))
            atomic_json(state_path, state)
            last_report = 0
            try:
                while process.poll() is None:
                    capacity(root, budget)
                    if time.time() >= state['deadline_unix']:
                        raise TimeoutError('Download stage deadline')
                    size = partial.stat().st_size if partial.exists() else 0
                    if size > expected['bytes'] or error_path.stat().st_size > budget['log_bytes']:
                        raise RuntimeError('Output size/log cap exceeded')
                    if time.monotonic() - last_report >= 30:
                        print(json.dumps(dict(archive=name, bytes=size, expected=expected['bytes'],
                                              attempt=index + 1)), flush=True)
                        last_report = time.monotonic()
                    time.sleep(1)
            finally:
                stop_owned(process)
                entry.update(returncode=process.returncode, ended_unix=time.time(), status='failed')
                atomic_json(state_path, state)
        response = None
        try:
            if head_path.stat().st_size > 65536:
                raise ValueError('Oversized GET headers')
            response = headers(head_path.read_text())
            check_get(response, expected, offset)
        except (OSError, ValueError):
            if partial.exists():
                with partial.open('r+b') as stream:
                    stream.truncate(offset)
            retryable = (process.returncode != 0 and
                         (response is None or response['status'] in (429, 500, 502, 503, 504)))
            entry['status'] = 'retryable_failure' if retryable else 'integrity_failure'
            atomic_json(state_path, state)
            if retryable and len(state['attempts']) < budget['max_attempts'] and time.time() < state['deadline_unix']:
                time.sleep(min(5 * (index + 1), max(0, state['deadline_unix'] - time.time())))
                continue
            raise
        if not partial.exists() and offset:
            raise ValueError('Owned partial disappeared during resume')
        new_size = partial.stat().st_size if partial.exists() else 0
        if process.returncode == 0 and new_size != expected['bytes']:
            raise ValueError('curl succeeded without the full registered object')
        entry['status'] = 'complete' if new_size == expected['bytes'] and process.returncode == 0 else 'partial'
        atomic_json(state_path, state)
        offset = new_size
        if offset < expected['bytes']:
            time.sleep(min(5 * (index + 1), max(0, state['deadline_unix'] - time.time())))
    if partial.stat().st_size != expected['bytes']:
        raise ValueError('Incomplete archive')
    with zipfile.ZipFile(partial) as archive:
        archive_index(archive)
    state.update(sha256=sha256(partial), integrity_digest='locally computed SHA256; not an official checksum',
                 complete=False, integrity_verified=True)
    atomic_json(state_path, state)
    os.link(partial, final)
    partial.unlink()
    state.update(complete=True, completed_unix=time.time())
    atomic_json(state_path, state)
    print(json.dumps(dict(archive=name, complete=True, bytes=expected['bytes'], sha256=state['sha256'])), flush=True)
    return state


def safe_relative(name):
    path = PurePosixPath(name)
    if not name or '\\' in name or '\x00' in name or path.is_absolute() or '..' in path.parts:
        raise ValueError('Unsafe archive/manifest path')
    if path.as_posix() != name.rstrip('/') or not path.parts:
        raise ValueError('Noncanonical archive/manifest path')
    return path


def archive_index(archive):
    result = {}
    for info in archive.infolist():
        safe_relative(info.orig_filename)
        if info.filename in result:
            raise ValueError('Duplicate ZIP member')
        kind = stat.S_IFMT(info.external_attr >> 16)
        if kind not in (0, stat.S_IFREG, stat.S_IFDIR) or info.flag_bits & 1:
            raise ValueError('Nonregular/encrypted ZIP member')
        result[info.filename] = info
    return result


def copy_member(archive, index, member, destination, config):
    info = index[member]
    limit = config['budget']['selected_member_bytes']
    if info.is_dir() or info.file_size > limit or info.file_size < 0:
        raise ValueError('Invalid/oversized selected ZIP member')
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    count, digest = 0, hashlib.sha256()
    with archive.open(info) as source, destination.open('xb') as output:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            count += len(block)
            if count > limit or count > info.file_size:
                raise ValueError('ZIP expansion limit exceeded')
            digest.update(block)
            output.write(block)
    if count != info.file_size:
        raise ValueError('Truncated ZIP member')
    return dict(bytes=count, sha256=digest.hexdigest(), member=member, crc32=info.CRC)


def validate_conventions(gate, config):
    required = dict(schema='cv.kitti_source_conventions.v1', confirmed=True,
                    config_sha256=config_digest(config), windows=config['windows'],
                    audit_windows=config['audit_windows'], gt_pose_reference='cam0',
                    rgb_camera='cam2', pose_direction='camera_to_world', rectified_input=True)
    if any(gate.get(key) != value for key, value in required.items()) or not gate.get('documents'):
        raise ValueError('Source camera/convention evidence gate is incomplete or mismatched')
    for document in gate['documents']:
        safe_relative(document['path'])
        if not document['path'].startswith('documents/') or not re.fullmatch('[a-f0-9]{64}', document['sha256']):
            raise ValueError('Invalid source evidence document identity')


def extract_documents(root, config, members):
    root = Path(root)
    archive_path = root / 'incoming' / 'devkit' / 'archive.zip'
    output = root / 'documents' / 'devkit'
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.documents_', dir=root))
    rows = {}
    with zipfile.ZipFile(archive_path) as archive:
        index = archive_index(archive)
        for member in members:
            safe_relative(member)
            rows[member] = copy_member(archive, index, member, temporary / member, config)
    atomic_directory(temporary, output)
    return rows


def validate_range_source(root, config, identity, *, check_sparse=False, manifest=None):
    """Verify selected-object evidence without claiming a full-object SHA256."""
    root = Path(root)
    proof_relative = 'documents/color_ranges.json'
    if (identity.get('source') != config['archives']['color'] or identity.get('sha256') is not None
            or identity.get('complete_archive') is not False
            or identity.get('integrity_method') != 'pinned_etag_zip_ranges_crc32_sha256'
            or identity.get('range_receipt_path') != proof_relative
            or not re.fullmatch('[a-f0-9]{64}', identity.get('range_receipt_sha256', ''))):
        raise ValueError('Invalid selected-range source identity')
    path = root / proof_relative
    if path.is_symlink() or sha256(path) != identity['range_receipt_sha256']:
        raise ValueError('Selected-range receipt hash mismatch')
    proof = json.loads(path.read_text())
    if (proof.get('schema') != 'cv.kitti_color_ranges.v1' or proof.get('config_sha256') != config_digest(config)
            or proof.get('source') != config['archives']['color'] or proof.get('complete') is not True
            or proof.get('complete_archive') is not False
            or proof.get('sparse_path') != 'incoming/color_ranges/selected.sparse.zip'):
        raise ValueError('Selected-range receipt/config mismatch')
    windows = dict(config['windows'], **config['audit_windows'])
    expected = {f'dataset/sequences/{seq}/image_2/{i:06d}.png'
                for seq, (a, b) in windows.items() for i in range(a, b)}
    members = proof.get('selected_members', {})
    if set(members) != expected:
        raise ValueError('Selected-range source member set differs from fixed windows')
    ranges = proof.get('ranges', [])
    if not ranges or len(ranges) > 10000:
        raise ValueError('Missing or excessive selected ranges')
    total = config['archives']['color']['bytes']
    spans = []
    for row in ranges:
        begin, end = row.get('begin'), row.get('end')
        if (type(begin) is not int or type(end) is not int or not 0 <= begin < end <= total
                or row.get('bytes') != end - begin or not re.fullmatch('[a-f0-9]{64}', row.get('sha256', ''))):
            raise ValueError('Invalid range extent/digest')
        safe_relative(row.get('cache_path', ''))
        if not row['cache_path'].startswith('incoming/color_ranges/'):
            raise ValueError('Range cache is outside its owned directory')
        spans.append((begin, end))
    merged = []
    for begin, end in sorted(spans):
        if merged and begin <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((begin, end))
    def covered(begin, end):
        return type(begin) is int and type(end) is int and any(a <= begin < end <= b for a, b in merged)
    for label in ('central_directory', 'tail'):
        row = proof.get(label, {})
        if not covered(row.get('begin'), row.get('end')) or not re.fullmatch('[a-f0-9]{64}', row.get('sha256', '')):
            raise ValueError('ZIP metadata is not covered by verified ranges')
    for name, row in members.items():
        if (type(row.get('bytes')) is not int or not 0 < row['bytes'] <= config['budget']['selected_member_bytes']
                or type(row.get('crc32')) is not int or not 0 <= row['crc32'] <= 0xffffffff
                or not covered(row.get('header_offset'), row.get('end_offset'))):
            raise ValueError('Selected member is not fully covered or has invalid metadata')
        if manifest is not None:
            output = manifest['files'].get(name, {})
            if output.get('bytes') != row['bytes'] or output.get('crc32') != row['crc32']:
                raise ValueError('Selected member differs from source-range receipt')
    if check_sparse:
        sparse = root / proof['sparse_path']
        if sparse.is_symlink() or sparse.stat().st_size != total:
            raise ValueError('Sparse selected ZIP has the wrong identity/length')
        with sparse.open('rb') as stream:
            for row in ranges:
                cache = root / row['cache_path']
                if cache.is_symlink() or cache.stat().st_size != row['bytes'] or sha256(cache) != row['sha256']:
                    raise ValueError('Cached range hash mismatch')
                stream.seek(row['begin'])
                remaining, digest = row['bytes'], hashlib.sha256()
                while remaining:
                    block = stream.read(min(1024 * 1024, remaining))
                    if not block:
                        raise ValueError('Sparse selected range truncated')
                    digest.update(block)
                    remaining -= len(block)
                if digest.hexdigest() != row['sha256']:
                    raise ValueError('Sparse selected range hash mismatch')
    return proof


def extract_subset(root, config, *, color_source=None):
    root = Path(root)
    gate = json.loads((root / 'source_conventions.json').read_text())
    validate_conventions(gate, config)
    windows = dict(config['windows'], **config['audit_windows'])
    selected = {
        'color': {f'dataset/sequences/{seq}/image_2/{i:06d}.png': f'dataset/sequences/{seq}/image_2/{i:06d}.png'
                  for seq, (a, b) in windows.items() for i in range(a, b)},
        'calib': {f'dataset/sequences/{seq}/calib.txt': f'dataset/sequences/{seq}/calib.txt' for seq in windows},
        # The official poses ZIP has a dataset/ prefix; normalize only the destination layout.
        'poses': {f'dataset/poses/{seq}.txt': f'poses/{seq}.txt' for seq in windows},
    }
    output = root / 'subset'
    if output.exists() or output.is_symlink():
        return verify_subset(output, config)
    staging = Path(tempfile.mkdtemp(prefix='.subset_', dir=root))
    files, identities, total = {}, {}, 0
    for name, members in selected.items():
        if name == 'color' and color_source is not None:
            identity = color_source['identity']
            proof = validate_range_source(root, config, identity, check_sparse=True)
            archive_path = root / proof['sparse_path']
            if Path(color_source['path']).resolve() != archive_path.resolve():
                raise ValueError('Selected sparse source path mismatch')
            identities[name] = identity
        else:
            folder = root / 'incoming' / name
            state = json.loads((folder / 'state.json').read_text())
            archive_path = folder / 'archive.zip'
            if (not state.get('complete') or state['source'] != config['archives'][name]
                    or state['config_sha256'] != config_digest(config) or sha256(archive_path) != state['sha256']):
                raise ValueError('Source archive integrity/identity failure')
            identities[name] = {key: state[key] for key in ('source', 'sha256')}
        with zipfile.ZipFile(archive_path) as archive:
            index = archive_index(archive)
            required_bytes = sum(index[member].file_size for member in members)
            total += required_bytes
            if total > config['budget']['selected_total_bytes']:
                raise ValueError('Selected subset expansion exceeds budget')
            capacity(root, config['budget'], needed=required_bytes)
            for member, relative in members.items():
                row = copy_member(archive, index, member, staging / relative, config)
                row['archive'] = name
                files[relative] = row
    devkit_state = json.loads((root / 'incoming' / 'devkit' / 'state.json').read_text())
    devkit_path = root / 'incoming' / 'devkit' / 'archive.zip'
    if (not devkit_state.get('complete') or devkit_state['source'] != config['archives']['devkit']
            or devkit_state['config_sha256'] != config_digest(config) or sha256(devkit_path) != devkit_state['sha256']):
        raise ValueError('Devkit source archive identity failure')
    identities['devkit'] = {key: devkit_state[key] for key in ('source', 'sha256')}
    documents = list(gate['documents'])
    if color_source is not None:
        documents.append(dict(path=color_source['identity']['range_receipt_path'],
                              sha256=color_source['identity']['range_receipt_sha256']))
    for document in documents:
        relative = document['path']
        source = root / relative
        if source.is_symlink() or sha256(source) != document['sha256']:
            raise ValueError('Convention source document changed')
        destination = staging / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        files[relative] = dict(bytes=destination.stat().st_size, sha256=sha256(destination), archive=None, member=None, crc32=None)
    atomic_json(staging / 'source_conventions.json', gate, replace=False)
    files['source_conventions.json'] = dict(bytes=(staging / 'source_conventions.json').stat().st_size,
                                           sha256=sha256(staging / 'source_conventions.json'),
                                           archive=None, member=None, crc32=None)
    manifest = dict(schema='cv.kitti_subset.v1', config_sha256=config_digest(config),
                    producer_sha256=sha256(__file__),
                    windows=config['windows'], audit_windows=config['audit_windows'],
                    archives=identities, files=files)
    atomic_json(staging / 'subset_manifest.json', manifest, replace=False)
    atomic_json(staging / 'complete.json', dict(manifest_sha256=sha256(staging / 'subset_manifest.json'),
                                               config_sha256=config_digest(config)), replace=False)
    verify_subset(staging, config)
    atomic_directory(staging, output)
    return manifest


def verify_subset(root, config):
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError('Subset root is not a real directory')
    manifest = json.loads((root / 'subset_manifest.json').read_text())
    complete = json.loads((root / 'complete.json').read_text())
    digest = config_digest(config)
    if (manifest.get('schema') != 'cv.kitti_subset.v1' or manifest.get('config_sha256') != digest
            or manifest.get('windows') != config['windows'] or manifest.get('audit_windows') != config['audit_windows']
            or complete != dict(config_sha256=digest, manifest_sha256=sha256(root / 'subset_manifest.json'))):
        raise ValueError('Subset manifest/config/completion mismatch')
    if set(manifest.get('archives', {})) != set(config['archives']):
        raise ValueError('Source archive identities are incomplete')
    for name, expected in config['archives'].items():
        identity = manifest['archives'][name]
        if name == 'color' and identity.get('integrity_method') == 'pinned_etag_zip_ranges_crc32_sha256':
            validate_range_source(root, config, identity, manifest=manifest)
        elif identity.get('source') != expected or not isinstance(identity.get('sha256'), str) or not re.fullmatch('[a-f0-9]{64}', identity['sha256']):
            raise ValueError('Source archive identity mismatch')
    actual = set()
    for path in root.rglob('*'):
        if path.is_symlink():
            raise ValueError('Subset contains a symlink')
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
        elif not path.is_dir():
            raise ValueError('Subset contains a nonregular entry')
    if actual != set(manifest['files']) | {'subset_manifest.json', 'complete.json'}:
        raise ValueError('Subset contains missing or extra files')
    for relative, row in manifest['files'].items():
        safe_relative(relative)
        path = root / relative
        if path.stat().st_size != row['bytes'] or sha256(path) != row['sha256']:
            raise ValueError('Subset file hash/size failure: ' + relative)
    gate = json.loads((root / 'source_conventions.json').read_text())
    validate_conventions(gate, config)
    for document in gate['documents']:
        if manifest['files'].get(document['path'], {}).get('sha256') != document['sha256']:
            raise ValueError('Convention evidence not bound by manifest')
    windows = dict(config['windows'], **config['audit_windows'])
    expected = {f'dataset/sequences/{seq}/image_2/{i:06d}.png' for seq, (a, b) in windows.items() for i in range(a, b)}
    expected |= {f'dataset/sequences/{seq}/calib.txt' for seq in windows}
    expected |= {f'poses/{seq}.txt' for seq in windows}
    data = {name for name in actual if name.startswith(('dataset/', 'poses/'))}
    if data != expected:
        raise ValueError('Subset does not match the exact registered source windows')
    for relative in data:
        row = manifest['files'][relative]
        archive_name = 'poses' if relative.startswith('poses/') else ('calib' if relative.endswith('/calib.txt') else 'color')
        original_member = 'dataset/' + relative if archive_name == 'poses' else relative
        if row.get('archive') != archive_name or row.get('member') != original_member:
            raise ValueError('Source member/archive provenance mismatch')
        crc = 0
        with (root / relative).open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                crc = zlib.crc32(block, crc)
        if row.get('crc32') != crc:
            raise ValueError('Source member CRC mismatch')
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['fetch', 'inspect', 'documents', 'extract', 'verify'])
    parser.add_argument('--root', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--archives', nargs='+', default=['calib', 'poses', 'devkit'])
    parser.add_argument('--members', nargs='*', default=[])
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    root = Path(args.root).resolve()
    if args.mode == 'fetch':
        for signum in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            signal.signal(signum, interrupted)
        for name in args.archives:
            fetch_archive(root, config, name)
    elif args.mode == 'inspect':
        for name in args.archives:
            with zipfile.ZipFile(root / 'incoming' / name / 'archive.zip') as archive:
                index = archive_index(archive)
                print(json.dumps(dict(archive=name, count=len(index),
                                      members=[dict(name=k, bytes=v.file_size) for k, v in list(index.items())[:100]])))
    elif args.mode == 'documents':
        print(json.dumps(extract_documents(root, config, args.members)))
    elif args.mode == 'extract':
        print(json.dumps(dict(complete=True, files=len(extract_subset(root, config)['files']))))
    else:
        print(json.dumps(dict(verified=True, files=len(verify_subset(root, config)['files']))))


if __name__ == '__main__':
    main()
