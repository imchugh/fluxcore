"""Guard that fluxcore is self-contained and standalone.

Every first-party import in the package and its tests must resolve inside
`fluxcore`. Network adapters (such as the TERN-EP pipeline) depend on
fluxcore, never the other way round, so an import of a bare `services`,
`orchestration`, `infrastructure` or `domain` module, or of any network
adapter package, would only work on a machine that happens to have that
adapter on its path.

fluxcore also calls out to nothing and uses only what it is passed
(StandaloneTestCase): no network or subprocess modules, no environment
variables, no working-directory or home-directory lookups, no fixed paths,
and temporary files only beside their targets. Its only reach outside its
arguments is its own packaged defaults (domain/constants.py: CONFIG_PATH).
"""

import ast
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCANNED = ["fluxcore", "tests"]


def _imported_top_levels(tree: ast.AST):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            yield node.lineno, node.module.split(".")[0]


def _is_allowed(top: str) -> bool:
    if top == "fluxcore" or top in sys.stdlib_module_names:
        return True
    # Anything else must be an installed third-party distribution, not a
    # first-party package living beside the repo.
    return not (ROOT / top).exists() and top not in {
        "domain",
        "infrastructure",
        "services",
        "orchestration",
        "tasks",
        "tools",
        "ui",
        "run",
        "facts",
        "logistics",
        "oversight",
    }


class SelfContainedTestCase(unittest.TestCase):
    def test_package_found(self):
        self.assertTrue((ROOT / "fluxcore" / "__init__.py").exists())

    def test_first_party_imports_stay_inside_fluxcore(self):
        violations = []
        for rel in SCANNED:
            for file in sorted((ROOT / rel).rglob("*.py")):
                tree = ast.parse(file.read_text(), filename=str(file))
                for lineno, top in _imported_top_levels(tree):
                    if not _is_allowed(top):
                        violations.append(f"{file.relative_to(ROOT)}:{lineno} {top}")
        self.assertEqual(violations, [], "\n".join(violations))


# Modules whose import means talking to the network or running programs.
OUTWARD_MODULES = {
    "aiohttp",
    "ftplib",
    "http",
    "httpx",
    "imaplib",
    "paramiko",
    "poplib",
    "requests",
    "smtplib",
    "socket",
    "ssl",
    "subprocess",
    "telnetlib",
    "urllib",
    "urllib3",
    "webbrowser",
    "xmlrpc",
}

# Attribute names whose use means reading the environment, the working or
# home directory, or running programs.
OUTWARD_ATTRIBUTES = {
    "environ",
    "getenv",
    "putenv",
    "unsetenv",
    "system",
    "popen",
    "execv",
    "execve",
    "execvp",
    "spawnv",
    "startfile",
    "getcwd",
    "chdir",
    "cwd",
    "home",
    "expanduser",
    "expandvars",
    "gettempdir",
}

TEMPFILE_CALLS = {"mkstemp", "mkdtemp", "NamedTemporaryFile", "TemporaryDirectory"}

# The only module that may locate files from its own position.
FILE_RELATIVE = {"fluxcore/domain/constants.py"}

# (file, line text) -> why it is allowed. Keep this short.
ALLOWED = {
    (
        "fluxcore/orchestration/run_from_file.py",
        "return control_file.parent / pathlib.Path(file_value).expanduser()",
    ): "expands '~' in a directory the caller's own control file names",
}


def outward_uses(rel: str, source: str) -> list[tuple[int, str]]:
    """(line, what) for each outward access in one module's source."""
    lines = source.splitlines()
    found = []
    for node in ast.walk(ast.parse(source)):
        what = None
        if isinstance(node, ast.Import):
            hits = [
                a.name for a in node.names if a.name.split(".")[0] in OUTWARD_MODULES
            ]
            what = f"imports {hits[0]}" if hits else None
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            if node.module.split(".")[0] in OUTWARD_MODULES:
                what = f"imports {node.module}"
            elif node.module == "os" and any(
                a.name in OUTWARD_ATTRIBUTES for a in node.names
            ):
                what = "imports an environment or process function from os"
        elif isinstance(node, ast.Attribute) and node.attr in OUTWARD_ATTRIBUTES:
            what = f"uses .{node.attr}"
        elif isinstance(node, ast.Name) and node.id == "__file__":
            what = None if rel in FILE_RELATIVE else "locates files from __file__"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            value = node.value
            if value.startswith(("/", "~/", "\\\\")) or value[1:3] == ":\\":
                what = f"fixed path {value[:30]!r}"
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in TEMPFILE_CALLS
            and not any(k.arg == "dir" for k in node.keywords)
        ):
            what = f"{node.func.attr} without dir= (the system temp folder)"
        if what and (rel, lines[node.lineno - 1].strip()) not in ALLOWED:
            found.append((node.lineno, what))
    return found


class StandaloneTestCase(unittest.TestCase):
    def test_fluxcore_calls_out_to_nothing(self):
        found = [
            f"{rel}:{line} {what}"
            for file in sorted((ROOT / "fluxcore").rglob("*.py"))
            for rel in [str(file.relative_to(ROOT))]
            for line, what in outward_uses(rel, file.read_text())
        ]
        self.assertEqual(found, [], "\n".join(found))

    def test_allowances_still_apply(self):
        stale = [
            key
            for key in ALLOWED
            if key[1]
            not in [line.strip() for line in (ROOT / key[0]).read_text().splitlines()]
        ]
        self.assertEqual(stale, [], "remove these from ALLOWED")

    def test_the_check_catches_outward_access(self):
        source = (
            "import os, subprocess\n"
            "from urllib.request import urlopen\n"
            "import tempfile\n"
            "home = os.environ['HOME']\n"
            "base = '/store/Raw_data'\n"
            "here = __file__\n"
            "tmp = tempfile.mkdtemp()\n"
            "ok = tempfile.mkdtemp(dir=base)\n"
        )
        found = sorted(what for _, what in outward_uses("fluxcore/x.py", source))
        self.assertEqual(
            found,
            sorted(
                [
                    "imports subprocess",
                    "imports urllib.request",
                    "uses .environ",
                    "fixed path '/store/Raw_data'",
                    "locates files from __file__",
                    "mkdtemp without dir= (the system temp folder)",
                ]
            ),
        )


if __name__ == "__main__":
    unittest.main()
