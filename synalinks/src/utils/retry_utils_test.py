# License Apache 2.0: (c) 2025-2026 Yoan Sallami (Synalinks Team)

import types

from synalinks.src import testing
from synalinks.src.utils import retry_utils


class _Response:
    def __init__(self, headers):
        self.headers = headers


class _RateLimitError(Exception):
    def __init__(self, headers=None, retry_after=None):
        self.response = _Response(headers) if headers is not None else None
        if retry_after is not None:
            self.retry_after = retry_after


def _retry_state(exc, attempt_number=1):
    """Minimal stand-in for a tenacity RetryCallState carrying a failed outcome."""
    outcome = types.SimpleNamespace(exception=lambda: exc, failed=True)
    return types.SimpleNamespace(outcome=outcome, attempt_number=attempt_number)


class RetryAfterSecondsTest(testing.TestCase):
    def test_reads_retry_after_header(self):
        exc = _RateLimitError(headers={"retry-after": "30"})
        self.assertEqual(retry_utils.retry_after_seconds(exc), 30.0)

    def test_reads_capitalized_header(self):
        exc = _RateLimitError(headers={"Retry-After": "12"})
        self.assertEqual(retry_utils.retry_after_seconds(exc), 12.0)

    def test_falls_back_to_attribute(self):
        exc = _RateLimitError(retry_after="7")
        self.assertEqual(retry_utils.retry_after_seconds(exc), 7.0)

    def test_none_when_absent(self):
        self.assertIsNone(retry_utils.retry_after_seconds(_RateLimitError()))

    def test_none_when_unparseable(self):
        # HTTP-date form isn't a plain seconds value -> fall back to backoff.
        exc = _RateLimitError(headers={"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"})
        self.assertIsNone(retry_utils.retry_after_seconds(exc))


class RateLimitAwareWaitTest(testing.TestCase):
    def test_honors_retry_after(self):
        wait = retry_utils.rate_limit_aware_wait(max_wait=60)
        exc = _RateLimitError(headers={"retry-after": "30"})
        self.assertEqual(wait(_retry_state(exc)), 30.0)

    def test_caps_at_max_wait(self):
        wait = retry_utils.rate_limit_aware_wait(max_wait=60)
        exc = _RateLimitError(headers={"retry-after": "200"})
        self.assertEqual(wait(_retry_state(exc)), 60)

    def test_falls_back_to_exponential_without_header(self):
        wait = retry_utils.rate_limit_aware_wait(max_wait=60)
        # No Retry-After -> exponential backoff, which grows with the attempt.
        first = wait(_retry_state(_RateLimitError(), attempt_number=1))
        later = wait(_retry_state(_RateLimitError(), attempt_number=3))
        self.assertGreater(later, first)


def _raised_from(outer, cause):
    """`outer` as litellm raises it: wrapping `cause` it caught."""
    try:
        try:
            raise cause
        except Exception as inner:
            raise outer from inner
    except Exception as exc:
        return exc


class _Status(Exception):
    def __init__(self, status_code):
        super().__init__(f"status {status_code}")
        self.status_code = status_code


class RefusedTest(testing.TestCase):
    def test_a_refused_key_is_refused(self):
        for status in (401, 402, 403):
            self.assertTrue(retry_utils.refused(_Status(status)))

    def test_a_missing_key_found_before_the_request_is_refused(self):
        import openai
        from google.auth.exceptions import DefaultCredentialsError

        # OpenAI, Azure, Mistral embeddings; Vertex AI; Gemini: each a 500 to litellm.
        for cause in (
            openai.OpenAIError("Missing credentials."),
            DefaultCredentialsError("Your default credentials were not found."),
            ValueError("Missing Gemini API key. Set the GEMINI_API_KEY ..."),
        ):
            self.assertTrue(retry_utils.refused(_raised_from(_Status(500), cause)))

    def test_what_a_retry_may_change_is_not_refused(self):
        import httpx
        import openai
        from google.auth.exceptions import RefreshError

        for exc in (
            _Status(500),
            _Status(429),
            _raised_from(_Status(500), ValueError("Expecting value: line 1 column 1")),
            _raised_from(_Status(500), RefreshError("timed out", retryable=True)),
            _raised_from(
                _Status(500),
                openai.APIConnectionError(
                    request=httpx.Request("POST", "https://api.openai.com")
                ),
            ),
        ):
            self.assertFalse(retry_utils.refused(exc))
