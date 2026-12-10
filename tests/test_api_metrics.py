import unittest
from types import SimpleNamespace

from starlette.requests import Request
from starlette.responses import Response

from src.api.main import (
    HTTP_REQUESTS,
    prometheus_metrics,
    record_http_metrics,
)


def make_request(path, route_path=None):
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": [],
        "server": ("localhost", 8000),
        "client": ("127.0.0.1", 12345),
    }

    if route_path is not None:
        scope["route"] = SimpleNamespace(path=route_path)

    return Request(scope)


class TestAPIMetrics(unittest.IsolatedAsyncioTestCase):

    async def test_health_request_is_counted(self):
        request = make_request("/health", "/health")

        async def call_next(_request):
            return Response("healthy", status_code=200)

        response = await record_http_metrics(request, call_next)

        self.assertEqual(response.status_code, 200)

        metrics = prometheus_metrics().body.decode()

        self.assertIn(
            'method="GET",route="/health",status_code="200"',
            metrics,
        )

    async def test_metrics_endpoint_does_not_count_itself(self):
        before = prometheus_metrics().body.decode()

        request = make_request("/metrics", "/metrics")

        async def call_next(_request):
            return Response("metrics", status_code=200)

        await record_http_metrics(request, call_next)

        after = prometheus_metrics().body.decode()

        self.assertEqual(
            before.count('route="/metrics"'),
            after.count('route="/metrics"'),
        )

    async def test_unmatched_route_uses_bounded_label(self):
        request = make_request("/unknown-private-path")

        async def call_next(_request):
            return Response("not found", status_code=404)

        response = await record_http_metrics(request, call_next)

        self.assertEqual(response.status_code, 404)

        metrics = prometheus_metrics().body.decode()

        self.assertIn('route="unmatched"', metrics)
        self.assertNotIn(
            'route="/unknown-private-path"',
            metrics,
        )


if __name__ == "__main__":
    unittest.main()
