from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / ".github/scripts/check_registry.py"
spec = importlib.util.spec_from_file_location("check_registry", SCRIPT)
registry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(registry)


def response(status, reason=None):
    versions = [
        {"version": "1.2.0", "status": "NodeVersionStatusActive"},
        {"version": "1.10.0", "status": "NodeVersionStatusActive"},
    ]
    if status:
        versions.append({"version": "2.0.0", "status": "NodeVersionStatus" + status, "status_reason": reason})
    return io.BytesIO(json.dumps(versions).encode())


class RegistryStatusTests(unittest.TestCase):
    def check(self, responses, after_upload=False):
        with tempfile.TemporaryDirectory() as folder:
            project = Path(folder) / "pyproject.toml"
            project.write_text('[project]\nname = "test-pack"\nversion = "2.0.0"\n', encoding="utf-8")
            summary = Path(folder) / "summary"
            env = {"GITHUB_STEP_SUMMARY": str(summary), "AFTER_UPLOAD": str(after_upload).lower()}
            log = io.StringIO()
            with patch.object(registry, "PROJECT", project), patch.dict(registry.os.environ, env), \
                    patch.object(registry, "urlopen", side_effect=responses) as request, \
                    patch.object(registry.time, "sleep"), redirect_stdout(log):
                code = registry.main()
            self.assertEqual(request.call_count, len(responses))
            self.assertEqual(request.call_args.args[0], "https://api.comfy.org/nodes/test-pack/versions?include_status_reason=true")
            return code, log.getvalue() + summary.read_text(encoding="utf-8")

    def test_exact_version_becomes_active_after_upload(self):
        code, output = self.check([response(None), response("Pending"), response("Active")], after_upload=True)
        self.assertEqual(code, 0)
        self.assertIn("::notice::", output)
        self.assertIn("Latest active version: 2.0.0", output)

    def test_flag_reports_policy_without_review_history(self):
        reason = json.dumps({"message": "policy-v0.10: information-disclosure", "by": "private@example.test",
                             "statusHistory": ["private source"]})
        code, output = self.check([response("Flagged", reason)])
        self.assertEqual(code, 1)
        self.assertIn("::error::", output)
        self.assertEqual(output.count("Flagged (policy-v0.10: information-disclosure)"), 2)
        self.assertIn("Latest active version: 1.10.0", output)
        self.assertNotIn("private", output)

    def test_inactive_or_missing_fails_without_untrusted_output(self):
        for status in (None, "Pending", "Deleted", "Unknown", "Fake\n::warning::private"):
            with self.subTest(status=status):
                code, output = self.check([response(status, "private")])
                self.assertEqual(code, 1)
                self.assertIn("check_only", output)
                self.assertNotIn("private", output)

    def test_retries_transient_failure_and_reports_unavailable_registry(self):
        code, output = self.check([TimeoutError("private"), io.BytesIO(b"invalid"), io.BytesIO(b"{}")])
        self.assertEqual(code, 1)
        self.assertIn("Unavailable", output)
        self.assertNotIn("private", output)

    def test_pending_does_not_turn_green_after_retry_limit(self):
        code, output = self.check([response("Pending") for _ in range(5)], after_upload=True)
        self.assertEqual(code, 1)
        self.assertIn("Pending", output)
