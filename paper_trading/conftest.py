# The repository-wide test run covers the existing UFGenius application.
# Run this snapshot's test suites separately from their own directories.
# See paper_trading/README.md.
from pathlib import Path

_here = Path(__file__).resolve().parent


def pytest_ignore_collect(collection_path, config):
    # Skip bundled tests when collecting from the enclosing repository root,
    # unless the user explicitly selected a path inside this directory.
    args = [Path(str(a).split("::")[0]) for a in config.args]
    cwd = Path(config.invocation_params.dir)
    for a in args:
        resolved = (a if a.is_absolute() else cwd / a).resolve()
        if resolved == _here or _here in resolved.parents:
            return None
    return True
