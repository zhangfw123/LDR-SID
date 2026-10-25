"""Package the modified source and local tokenizer assets without runtime files."""
import argparse
import getpass
import hashlib
import json
from pathlib import Path
import re
import zipfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='../anonymous_submission_code.zip')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    top = ['README.md', 'requirements.txt', 'requirements-lock.txt', 'pytest.ini']
    selected = [root / name for name in top if (root / name).is_file()]
    for directory in ['RQ-VAE', 'TIGER', 'scripts', 'configs', 'tests']:
        selected += [p for p in (root / directory).rglob('*')
                     if p.is_file() and p.suffix in {'.py', '.sh', '.json', '.model'}
                     and '__pycache__' not in p.parts]
    files = {}
    username = getpass.getuser()
    for path in sorted(selected):
        data = path.read_bytes()
        relative = path.relative_to(root).as_posix()
        if path.suffix != '.model':
            content = data.decode('utf-8')
            if re.search(r'/(?:Users|home)/[^/\s]+/', content):
                raise ValueError('Local account path found in ' + relative)
            if len(username) > 4 and re.search(r'\b' + re.escape(username) + r'\b', content, re.I):
                raise ValueError('Local account name found in ' + relative)
        files[relative] = data
    manifest = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    files['MANIFEST.json'] = (json.dumps(manifest, indent=2) + '\n').encode()
    output = Path(args.output).absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            entry = zipfile.ZipInfo('anonymous_code/' + name, date_time=(2026, 1, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.create_system = 3
            entry.external_attr = (0o100755 if name.endswith('.sh') else 0o100644) << 16
            archive.writestr(entry, data)
    print(json.dumps({'archive': output.name, 'entries': len(files),
                      'sha256': hashlib.sha256(output.read_bytes()).hexdigest()}, indent=2))


if __name__ == '__main__':
    main()
