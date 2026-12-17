# Local checks

Use a fresh Python 3.12 environment on Linux. The integration suite starts local services, sockets and pseudo-terminals. Keep it isolated from physical equipment.

```bash
python -m pip install -e ".[dev,mhs,quality]"
ruff check labframe labframe_mhs tests examples/wire_check.py
mypy --strict --follow-imports=silent labframe/drivers.py examples/wire_check.py
python -m pytest -q
python -m build
twine check --strict dist/*
```

Changes to driver commands should include an emulator test that observes the actual command stream and a fault case. For a change to policy, test both sides of the limit, unknown readings, and the event record. Keep data synthetic. The automated checks do not use physical devices or call model APIs.
