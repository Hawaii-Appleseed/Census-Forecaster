"""scripts/publish.py refuses to run without the units_rs extension, and scripts/new_worktree.py installs it."""
from __future__ import annotations

import importlib.util
import subprocess
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_publish_stops_before_running_anything_without_the_extension(monkeypatch, capsys):
    from tax_modeler import rust_ext
    from tax_modeler.liability import rust_taxcalc

    publish = _script("publish")
    ran = []
    monkeypatch.setattr("sys.argv", ["publish.py"])
    monkeypatch.setattr(publish, "_uncommitted_code", lambda: [])
    monkeypatch.setattr(publish.rerun_models, "main", lambda *a: ran.append(a) or 1)

    monkeypatch.setattr(rust_taxcalc, "extension", lambda: None)
    assert publish.main() == 1 and ran == []
    assert "uv pip install ./packages/units_rs" in capsys.readouterr().err

    monkeypatch.setattr(rust_taxcalc, "extension", lambda: types.SimpleNamespace(SOURCE_HASH="an older build"))
    assert publish.main() == 1 and ran == []
    assert "other sources" in capsys.readouterr().err

    monkeypatch.setattr(rust_taxcalc, "extension", lambda: types.SimpleNamespace(SOURCE_HASH=rust_ext.source_hash()))
    assert publish.main() == 1 and len(ran) == 1      # gets as far as the rerun (stubbed to fail)


def test_new_worktree_installs_the_extension_or_warns_without_rust(tmp_path, monkeypatch, capsys):
    wt = _script("new_worktree")
    calls = []
    monkeypatch.setattr(wt.subprocess, "run",
                        lambda cmd, **kw: calls.append((cmd, kw)) or subprocess.CompletedProcess(cmd, 0))
    assert wt._install_rust_extension(tmp_path) is False and calls == []      # a tree without the crate
    (tmp_path / "packages/units_rs").mkdir(parents=True)

    monkeypatch.setenv("PATH", str(tmp_path / "none"))
    monkeypatch.setattr(wt, "CARGO_DIRS", ())
    assert wt._install_rust_extension(tmp_path) is False and calls == []
    assert "no Rust toolchain" in capsys.readouterr().err

    cargo = tmp_path / "rust/cargo"
    cargo.parent.mkdir()
    cargo.write_text("#!/bin/sh\n")
    cargo.chmod(0o755)
    monkeypatch.setattr(wt, "CARGO_DIRS", (cargo.parent,))                    # found although not on PATH
    assert wt._install_rust_extension(tmp_path) is True
    (cmd, kw), = calls
    assert cmd[-1] == "./packages/units_rs" and str(tmp_path / ".venv/bin/python") in cmd
    assert kw["cwd"] == tmp_path and str(cargo.parent) in kw["env"]["PATH"]
