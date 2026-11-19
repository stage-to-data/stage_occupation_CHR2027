"""Read checkout-local .env settings without changing the process environment."""
import os
from pathlib import Path
import re


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def _read_dotenv(path):
    """Read literal KEY=value paths, optional quotes, and # comments.

    Values are not shell code: escapes and variable interpolation are not
    evaluated. This small format needs no additional environment dependency.
    """
    if not path.is_file():
        return {}
    settings = {}
    for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        match = re.fullmatch(r'([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)', line)
        if match is None:
            raise ValueError(f'Invalid .env assignment at {path}:{number}')
        key, value = match.groups()
        if value.startswith(('"', "'")):
            quoted = re.fullmatch(r'''(['"])(.*?)\1\s*(?:#.*)?''', value)
            if quoted is None:
                raise ValueError(f'Invalid .env quoting at {path}:{number}')
            value = quoted.group(2)
        else:
            value = re.split(r'\s+#', value, maxsplit=1)[0].rstrip()
        settings[key] = value
    return settings


_DOTENV = _read_dotenv(REPOSITORY_ROOT / '.env')


def get_setting(name, default=None):
    """Explicit process settings override .env; absent keys use code defaults."""
    return os.environ.get(name, _DOTENV.get(name, default))
