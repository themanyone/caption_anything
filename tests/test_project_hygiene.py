#!/usr/bin/env python
##
## Copyright 2024 Henry Kroll <nospam@thenerdshow.com>
##
## This program is free software; you can redistribute it and/or modify
## it under the terms of the GNU General Public License as published by
## the Free Software Foundation; either version 2 of the License, or
## (at your option) any later version.
##
## This program is distributed in the hope that it will be useful,
## but WITHOUT ANY WARRANTY; without even the implied warranty of
## MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
## GNU General Public License for more details.
##
## You should have received a copy of the GNU General Public License
## along with this program; if not, write to the Free Software
## Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston,
## MA 02110-1301, USA.
##
"""Repo-level checks that catch silent breakage.

An import nobody declared, a CSS class renamed on one side only, or a tunable
that no longer matches what Whisper wants all fail here instead of at runtime.
"""

import ast
import operator
import re
import sys

import support

APP_FILES = ("interface.py", "caption_anything.py", "caption_client.py", "tqdm_loader.py")
CORE = "requirements.txt"
JAX_EXTRA = "optional-jax-requirements.txt"

# Import names that differ from the distribution that provides them.
RENAMES = {"gi": "pygobject", "whisper_jax": "whisper-jax"}

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def literal(node):
    """literal_eval plus simple arithmetic, so `max_duration = 120 * 60` parses."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](literal(node.left), literal(node.right))
    raise ValueError


def normalized(name):
    return RENAMES.get(name, name).lower().replace("_", "-")


def declared(filename):
    """Distribution names listed in a requirements file, comments ignored."""
    names = set()
    for line in (support.ROOT / filename).read_text().splitlines():
        match = re.match(r"[A-Za-z0-9._-]+", line.split("#")[0].strip())
        if match:
            names.add(normalized(match.group()))
    return names


def imported():
    """Third-party packages the app imports, by distribution name."""
    names = set()
    local = {name[:-len(".py")] for name in APP_FILES}
    for filename in APP_FILES:
        tree = ast.parse((support.ROOT / filename).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names.add(node.module.split(".")[0])
    return {normalized(n) for n in names if n not in sys.stdlib_module_names and n not in local}


def constants(filename):
    """Module-level literals, read from the source so nothing gets imported."""
    values = {}
    for node in ast.parse((support.ROOT / filename).read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                try:
                    values[target.id] = literal(node.value)
                except ValueError:
                    pass
    return values


class TestRequirements:
    def test_both_files_are_present(self):
        for filename in (CORE, JAX_EXTRA):
            assert (support.ROOT / filename).is_file()

    def test_every_import_is_declared_somewhere(self):
        missing = imported() - declared(CORE) - declared(JAX_EXTRA)
        assert missing == set()

    def test_the_heavy_backend_stays_out_of_the_core_file(self):
        # jaxlib comes in transitively with jax, so it is not declared directly.
        heavy = {"jax", "whisper-jax", "transformers"}
        assert not heavy & declared(CORE)
        assert heavy <= declared(JAX_EXTRA)

    def test_no_package_is_listed_in_both_files(self):
        assert not declared(CORE) & declared(JAX_EXTRA)


class TestStylesheet:
    def test_stylesheet_sits_next_to_the_code(self):
        """interface.py loads it by relative path, so its location matters."""
        assert (support.ROOT / "style.css").is_file()

    def test_every_class_the_app_applies_is_defined(self):
        css = (support.ROOT / "style.css").read_text()
        applied = set()
        for filename in APP_FILES:
            source = (support.ROOT / filename).read_text()
            for call in re.finditer(r"set_css_classes\(\[(.*?)\]\)", source):
                applied.update(re.findall(r"['\"]([^'\"]+)['\"]", call.group(1)))
        assert applied
        for name in applied:
            assert re.search(rf"\.{re.escape(name)}\b", css), f"{name} is not in style.css"


class TestTunables:
    def test_recording_matches_what_whisper_expects(self):
        settings = constants("interface.py")
        assert settings["sample_rate"] == 16000
        assert settings["channels"] == 1
        assert settings["chunk_time"] > 0
        assert settings["max_duration"] > 0

    def test_the_model_window_covers_a_recording_chunk(self):
        loader = constants("tqdm_loader.py")
        assert loader["CHUNK_LENGTH_S"] >= constants("interface.py")["chunk_time"]
        assert loader["BATCH_SIZE"] >= 1
        assert loader["checkpoint"].startswith("openai/whisper-")