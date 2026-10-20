"""Find the project folder."""
from pathlib import Path

def find_project_root(start=None):
    p=Path(start or Path.cwd()).resolve()
    for candidate in [p,*p.parents]:
        if (candidate/'src').is_dir() and (candidate/'notebooks').is_dir():return candidate
    raise FileNotFoundError('Run inside the project directory')
