import ast
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import requests


def load_submit_diagnostic():
    source = Path("src/ui/streamlit_app.py").read_text()
    tree = ast.parse(source)

    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "submit_diagnostic"
    )

    module = ast.Module(
        body=[function],
        type_ignores=[],
    )

    namespace = {
        "requests": requests,
        "API_BASE_URL": "http://test-api:8000",
    }

    exec(
        compile(module, "streamlit_app.py", "exec"),
        namespace,
    )

    return namespace["submit_diagnostic"]


class FakeUpload:
    name = "bearing_test.mat"

    def getvalue(self):
        return b"test recording"


class TestStreamlitAPIClient(unittest.TestCase):

    def setUp(self):
        self.submit_diagnostic = load_submit_diagnostic()

    @patch("requests.post")
    def test_investigation_is_disabled_by_default(self, mock_post):
        response = MagicMock()
        response.json.return_value = {"status": "ok"}
        mock_post.return_value = response

        result, error = self.submit_diagnostic(FakeUpload())

        self.assertIsNone(error)
        self.assertEqual(result, {"status": "ok"})

        call = mock_post.call_args

        self.assertEqual(
            call.kwargs["data"],
            {"include_investigation": "false"},
        )

    @patch("requests.post")
    def test_investigation_can_be_enabled(self, mock_post):
        response = MagicMock()
        response.json.return_value = {
            "maintenance_investigation": {
                "human_approval_required": True,
            }
        }
        mock_post.return_value = response

        result, error = self.submit_diagnostic(
            FakeUpload(),
            include_investigation=True,
        )

        self.assertIsNone(error)
        self.assertTrue(
            result["maintenance_investigation"][
                "human_approval_required"
            ]
        )

        call = mock_post.call_args

        self.assertEqual(
            call.kwargs["data"],
            {"include_investigation": "true"},
        )


if __name__ == "__main__":
    unittest.main()
