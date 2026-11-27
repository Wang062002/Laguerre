"""Run preparation tests and persist their results without changing advisor code."""
import io
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
stream = io.StringIO()
suite = unittest.defaultTestLoader.discover(str(ROOT/'tests'))
result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
report = ROOT/'reports/preparation'
report.mkdir(parents=True, exist_ok=True)
(report/'unit_tests.log').write_text(stream.getvalue(), encoding='utf-8')
summary = {'tests_run': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
           'expected_failures': len(result.expectedFailures), 'unexpected_successes': len(result.unexpectedSuccesses),
           'passed_without_unexpected_failures': result.wasSuccessful(),
           'known_limitations': ['IoU 0.5 matching tie can reuse one prediction for multiple GT instances']}
(report/'unit_tests.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(stream.getvalue())
raise SystemExit(0 if result.wasSuccessful() else 1)
