"""Trusted runners passed as inline code to the read-only test sandbox."""

UNIT = """
import json, sys, unittest
suite = unittest.TestLoader().discover(start_dir=sys.argv[1], pattern=sys.argv[2])
result = unittest.TextTestRunner(verbosity=2).run(suite)
skipped = len(result.skipped)
passed = result.testsRun - skipped - len(result.errors) - len(result.failures)
print("DISPATCH_VERIFICATION " + json.dumps({"passed": passed, "skipped": skipped}), flush=True)
raise SystemExit(not result.wasSuccessful() or passed < 1 or skipped != 0)
"""

SIMULATION = """
import json, sys
import pytest

class Metrics:
    passed = 0
    skipped = 0

    def pytest_runtest_logreport(self, report):
        self.passed += int(report.when == "call" and report.passed)
        self.skipped += int(report.skipped)

    def pytest_collectreport(self, report):
        self.skipped += int(report.skipped)

metrics = Metrics()
status = pytest.main(["-q", "-p", "no:cacheprovider", "--ignore=.git", *sys.argv[1:]], plugins=[metrics])
print("DISPATCH_VERIFICATION " + json.dumps({"passed": metrics.passed, "skipped": metrics.skipped}), flush=True)
raise SystemExit(status or metrics.passed < 1 or metrics.skipped != 0)
"""
