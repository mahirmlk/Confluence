import asyncio

from app.middleware.request_size import RequestBodyLimitMiddleware


def _request(*, headers=(), messages=(), raise_on_disconnect=False):
    async def run():
        queue = list(messages)
        responses = []
        called = False

        async def receive():
            if queue:
                return queue.pop(0)
            return {"type": "http.disconnect"}

        async def send(message):
            responses.append(message)

        async def echo(scope, receive, send):
            nonlocal called
            called = True
            chunks = []
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    if raise_on_disconnect:
                        raise RuntimeError("request stream ended")
                    break
                chunks.append(message.get("body", b""))
                if not message.get("more_body", False):
                    break
            body = b"".join(chunks)
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": body, "more_body": False})

        wrapped = RequestBodyLimitMiddleware(echo, max_bytes=8)
        await wrapped({"type": "http", "method": "POST", "headers": list(headers)}, receive, send)
        return called, responses

    return asyncio.run(run())


def _response(responses):
    return responses[0]["status"], responses[1]["body"]


def test_request_body_at_limit_is_forwarded_without_buffering_contract_change():
    called, responses = _request(
        headers=((b"content-length", b"8"),),
        messages=({"type": "http.request", "body": b"1234", "more_body": True},
                  {"type": "http.request", "body": b"5678", "more_body": False}),
    )

    assert called
    assert _response(responses) == (200, b"12345678")


def test_declared_multipart_body_over_limit_is_rejected_before_route_parsing():
    called, responses = _request(
        headers=((b"content-type", b"multipart/form-data; boundary=abc"),
                 (b"content-length", b"9")),
        messages=(),
    )

    assert not called
    status, body = _response(responses)
    assert status == 413
    assert b"REQUEST_TOO_LARGE" in body


def test_streamed_body_over_limit_including_multipart_overhead_is_rejected():
    multipart = b"--abc\r\nX: y\r\n\r\n123456789\r\n--abc--\r\n"
    called, responses = _request(
        headers=((b"content-type", b"multipart/form-data; boundary=abc"),),
        messages=({"type": "http.request", "body": multipart[:7], "more_body": True},
                  {"type": "http.request", "body": multipart[7:], "more_body": False}),
    )

    assert called
    status, body = _response(responses)
    assert status == 413
    assert b"REQUEST_TOO_LARGE" in body


def test_actual_streamed_body_cannot_exceed_a_smaller_declared_length():
    called, responses = _request(
        headers=((b"content-length", b"3"),),
        messages=({"type": "http.request", "body": b"123456789", "more_body": False},),
    )

    assert called
    assert _response(responses)[0] == 413


def test_stream_overflow_still_returns_413_when_downstream_aborts_on_disconnect():
    called, responses = _request(
        messages=({"type": "http.request", "body": b"123456789", "more_body": False},),
        raise_on_disconnect=True,
    )

    assert called
    status, body = _response(responses)
    assert status == 413
    assert b"REQUEST_TOO_LARGE" in body


def test_malformed_content_length_is_rejected():
    called, responses = _request(headers=((b"content-length", b"invalid"),))

    assert not called
    assert _response(responses)[0] == 400
