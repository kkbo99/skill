import tempfile
import unittest
from pathlib import Path

from scripts.docs.check import link_errors, markdown_links, module_errors, svg_topology, task_errors
from scripts.docs.graph import import_edges


class WorkspaceChecks(unittest.TestCase):
    def test_links_skip_fences_and_read_reference_links(self):
        body = '[report][proof]\n\n[proof]: evidence.json\n\n```md\n[x](fake.md)\n```\n'
        self.assertEqual(list(markdown_links(body)), ['evidence.json'])

    def test_task_with_unknown_status_and_missing_formal_acceptance(self):
        self.assertTrue(any('状态' in error for error in task_errors([{'id': 'X-1', 'status': 'Done'}])))
        errors = task_errors([{'id': 'X-1', 'status': 'Accepted'}])
        self.assertTrue(any('确认' in error for error in errors))

    def test_accepted_module_requires_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            record = {'id': 'X', 'source': 'missing.py', 'acceptance': 'Accepted'}
            errors = module_errors([record], Path(tmp), {'X-1': {'status': 'Accepted'}})
            self.assertTrue(any('missing.py' in error for error in errors))
            self.assertTrue(any('证据' in error for error in errors))

    def test_external_evidence_and_placeholder_approval_do_not_qualify(self):
        row = {
            'id': 'X-1', 'status': 'Accepted',
            'evidence': '[external](https://example.org/evidence/run.json)',
            'approval': '[placeholder](#review)', 'commit': 'garbage',
        }
        errors = task_errors([row])
        self.assertTrue(any('证据' in error for error in errors))
        self.assertTrue(any('确认' in error for error in errors))
        self.assertTrue(any('commit' in error for error in errors))

    def test_checks_nested_repository_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            page = root / 'docs' / 'index.md'
            page.parent.mkdir()
            page.write_text('[missing](evidence/missing.log) [escape](../../escape)')
            self.assertEqual(len(link_errors(page, root)), 2)

    def test_empty_registries_are_rejected(self):
        self.assertTrue(task_errors([]))
        self.assertTrue(module_errors([], Path("."), {}))

    def test_svg_topology_uses_actual_graph_groups(self):
        svg = """<svg xmlns="http://www.w3.org/2000/svg">
          <g class="node"><title>a</title></g>
          <g class="node"><title>b</title></g>
          <g class="edge"><title>a-&gt;b</title></g>
          <g class="graph"><title>layout</title></g>
        </svg>"""
        self.assertEqual(svg_topology(svg), ({"a", "b"}, {("a", "b")}))

    def test_ast_handles_relative_function_local_and_absolute_imports(self):
        sources = {
            'dexdemo': ('dexdemo/__init__.py', ''),
            'dexdemo.p': ('dexdemo/p/__init__.py', ''),
            'dexdemo.p.x': ('dexdemo/p/x.py', 'from .. import z\ndef f():\n    from .y import item\n'),
            'dexdemo.p.y': ('dexdemo/p/y.py', 'import dexdemo.z\n'),
            'dexdemo.z': ('dexdemo/z.py', 'import math\n'),
        }
        self.assertEqual(import_edges(sources), {
            ('dexdemo.p.x', 'dexdemo.z'), ('dexdemo.p.x', 'dexdemo.p.y'),
            ('dexdemo.p.y', 'dexdemo.z'),
        })
