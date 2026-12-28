"""Minimal OpenAI-compatible vLLM API server shim for HYV4 Flash on Cambricon MLU.

The Tuner Port vLLM adapter launches ``python -m vllm.entrypoints.openai.api_server``
with the standard vLLM flags. On an installed stack with no vLLM wheel this
module serves the endpoints the evaluator consumes:

* ``GET /health``
* ``GET /v1/models``
* ``POST /v1/completions`` (plain JSON and ``stream=true`` SSE)

All model parameters, forwards and token selection run on the MLU cards in
``hy4_service.HY4Service``. The host only parses HTTP requests, tokenizes
text and formats JSON payloads.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from wsgiref.simple_server import WSGIRequestHandler, make_server

import hy4_service

_STATUS_TEXT = {
    200: "OK",
    400: "Bad Request",
    404: "Not Found",
    405: "Method Not Allowed",
    500: "Internal Server Error",
}
_MAX_BODY_BYTES = 8 * 1024 * 1024


def _log(message):
    print(f"[hy4-api] {message}", flush=True)


class ApiError(ValueError):
    """HTTP-facing request problem."""

    def __init__(self, message, *, status=400, code="invalid_request_error"):
        super().__init__(message)
        self.status = int(status)
        self.code = str(code)


def _error_payload(message, code):
    return {
        "error": {
            "message": str(message),
            "type": "invalid_request_error" if code != "server_error" else "server_error",
            "code": code,
        }
    }


def _json_response(start_response, status, payload):
    body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
    phrase = _STATUS_TEXT.get(status, "OK")
    start_response(
        f"{status} {phrase}",
        [
            ("Content-Type", "application/json"),
            ("Content-Length", str(len(body))),
        ],
    )
    return [body]


def _sse_chunk(payload):
    return ("data: " + json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n\n").encode(
        "utf-8"
    )


def build_arg_parser():
    parser = argparse.ArgumentParser(
        prog="vllm.entrypoints.openai.api_server",
        description="HYV4 Flash MLU OpenAI-compatible service shim",
        allow_abbrev=False,
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--served-model-name", action="append", default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    return parser


def parse_args(argv=None):
    parser = build_arg_parser()
    args, unknown = parser.parse_known_args(argv)
    if unknown:
        _log(f"ignoring unrecognized arguments: {unknown}")
    if args.tensor_parallel_size < 1:
        raise ApiError("--tensor-parallel-size must be >= 1")
    if not 1 <= args.port <= 65535:
        raise ApiError("--port must be in 1..65535")
    if args.max_model_len is not None and args.max_model_len < 1:
        raise ApiError("--max-model-len must be a positive integer")
    names = []
    for item in args.served_model_name or []:
        for part in str(item).split(","):
            part = part.strip()
            if part and part not in names:
                names.append(part)
    if not names:
        leaf = str(args.model).rstrip("/").split("/")[-1]
        names = [leaf or "hy4-1-flash"]
    args.served_model_names = names
    return args


class OpenAIApp:
    """WSGI application implementing the Port evaluator's OpenAI subset."""

    def __init__(self, service, served_model_names):
        self.service = service
        self.served_model_names = list(served_model_names)
        self.default_model = self.served_model_names[0]
        self.created = int(time.time())

    # -- helpers -------------------------------------------------------------

    def _models_payload(self):
        return {
            "object": "list",
            "data": [
                {
                    "id": name,
                    "object": "model",
                    "created": self.created,
                    "owned_by": "tuner",
                }
                for name in self.served_model_names
            ],
        }

    def _resolve_model(self, payload):
        requested = payload.get("model")
        if requested is None:
            return self.default_model
        if not isinstance(requested, str) or requested not in self.served_model_names:
            raise ApiError(
                f"model {requested!r} is not served; available: {self.served_model_names}",
                status=404,
                code="model_not_found",
            )
        return requested

    def _read_json(self, environ):
        raw_length = environ.get("CONTENT_LENGTH") or environ.get("HTTP_CONTENT_LENGTH") or "0"
        try:
            length = int(raw_length)
        except (TypeError, ValueError) as error:
            raise ApiError(f"invalid Content-Length: {raw_length!r}") from error
        if length <= 0:
            raise ApiError("request body is empty")
        if length > _MAX_BODY_BYTES:
            raise ApiError("request body is too large")
        raw = environ["wsgi.input"].read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as error:
            raise ApiError(f"invalid JSON body: {error}") from error
        if not isinstance(payload, dict):
            raise ApiError("request body must be a JSON object")
        return payload

    @staticmethod
    def _parse_prompt(payload):
        if "prompt" not in payload:
            raise ApiError("prompt is required")
        prompt = payload.get("prompt")
        if isinstance(prompt, str):
            if not prompt:
                raise ApiError("prompt must not be empty")
            return prompt
        if isinstance(prompt, list) and prompt and all(type(item) is int for item in prompt):
            return prompt
        raise ApiError("prompt must be a nonempty string or a list of token ids")

    @staticmethod
    def _parse_max_tokens(payload):
        value = payload.get("max_tokens")
        if value is None:
            return 16
        if type(value) is not int or value < 1:
            raise ApiError("max_tokens must be a positive integer")
        return value

    @staticmethod
    def _parse_logprobs(payload):
        value = payload.get("logprobs")
        if value is None or value is False:
            return None
        if value is True:
            return 1
        if type(value) is not int or value < 0:
            raise ApiError("logprobs must be a non-negative integer")
        return value

    @staticmethod
    def _parse_bool(payload, name, default=False):
        value = payload.get(name, default)
        if type(value) is not bool:
            raise ApiError(f"{name} must be a boolean")
        return value

    # -- endpoints -----------------------------------------------------------

    def _completions(self, environ, start_response):
        payload = self._read_json(environ)
        model_id = self._resolve_model(payload)
        prompt = self._parse_prompt(payload)
        max_tokens = self._parse_max_tokens(payload)
        logprobs = self._parse_logprobs(payload)
        stream = self._parse_bool(payload, "stream", False)
        ignore_eos = self._parse_bool(payload, "ignore_eos", False)
        with_logprobs = logprobs is not None and logprobs > 0

        try:
            steps_iter = self.service.iter_generate(
                prompt, max_tokens, logprobs=logprobs, ignore_eos=ignore_eos
            )
        except hy4_service.RequestError as error:
            raise ApiError(str(error)) from error

        completion_id = f"cmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        if stream:
            return self._stream_response(
                start_response, steps_iter, model_id, completion_id, created, with_logprobs
            )
        steps = list(steps_iter)
        if not steps:
            raise ApiError("generation produced no tokens")
        body = hy4_service.completion_payload(
            steps, model_id, completion_id, created, with_logprobs
        )
        return _json_response(start_response, 200, body)

    def _stream_response(
        self, start_response, steps_iter, model_id, completion_id, created, with_logprobs
    ):
        def events():
            steps = []
            try:
                for step in steps_iter:
                    steps.append(step)
                    chunk = hy4_service.stream_choice_event(
                        step, model_id, completion_id, created, with_logprobs
                    )
                    yield _sse_chunk(chunk)
                    if step["finish_reason"] == "stop":
                        break
                if not steps:
                    yield _sse_chunk(
                        _error_payload("generation produced no tokens", "server_error")
                    )
                    return
                done = hy4_service.stream_done_event(steps, model_id, completion_id, created)
                yield _sse_chunk(done)
                yield b"data: [DONE]\n\n"
            except Exception as error:  # noqa: BLE001 - report mid-stream failures as an SSE event.
                _log(f"stream failure: {type(error).__name__}: {error}")
                yield _sse_chunk(_error_payload(f"{type(error).__name__}: {error}", "server_error"))

        start_response(
            "200 OK",
            [
                ("Content-Type", "text/event-stream"),
                ("Cache-Control", "no-cache"),
            ],
        )
        return events()

    def __call__(self, environ, start_response):
        method = str(environ.get("REQUEST_METHOD", "")).upper()
        path = str(environ.get("PATH_INFO", "/")).rstrip("/") or "/"
        try:
            if path == "/health":
                if method not in ("GET", "HEAD"):
                    raise ApiError("method not allowed", status=405, code="method_not_allowed")
                return _json_response(start_response, 200, {"status": "ok"})
            if path in ("/v1/models", "/models"):
                if method not in ("GET", "HEAD"):
                    raise ApiError("method not allowed", status=405, code="method_not_allowed")
                return _json_response(start_response, 200, self._models_payload())
            if path in ("/v1/completions", "/completions"):
                if method != "POST":
                    raise ApiError("method not allowed", status=405, code="method_not_allowed")
                return self._completions(environ, start_response)
            raise ApiError(f"unknown endpoint {method} {path}", status=404, code="not_found")
        except ApiError as error:
            _log(f"{method} {path} -> {error.status}: {error}")
            return _json_response(
                start_response, error.status, _error_payload(error, error.code)
            )
        except hy4_service.RequestError as error:
            _log(f"{method} {path} -> 400: {error}")
            return _json_response(start_response, 400, _error_payload(error, "invalid_request_error"))
        except Exception as error:  # noqa: BLE001 - keep the server alive and report the failure.
            _log(f"{method} {path} -> 500: {type(error).__name__}: {error}")
            return _json_response(start_response, 500, _error_payload(error, "server_error"))


class _LoggingRequestHandler(WSGIRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, fmt, *arguments):
        _log("http " + (fmt % arguments))


def create_app(service, served_model_names):
    return OpenAIApp(service, served_model_names)


def serve(service, args):
    app = create_app(service, args.served_model_names)
    server = make_server(
        args.host, args.port, app, handler_class=_LoggingRequestHandler
    )
    _log(
        f"serving {args.served_model_names} on http://{args.host}:{args.port} "
        f"model={args.model} dtype={args.dtype} tp={args.tensor_parallel_size} "
        f"max_model_len={args.max_model_len} enforce_eager={args.enforce_eager}"
    )
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        _log("interrupted")
    finally:
        server.server_close()


def main(argv=None):
    try:
        args = parse_args(argv)
        _log(f"loading HYV4 Flash service: model={args.model}")
        service = hy4_service.HY4Service(
            args.model,
            dtype=args.dtype,
            max_model_len=args.max_model_len,
            tensor_parallel_size=args.tensor_parallel_size,
            served_model_names=args.served_model_names,
        )
        service.load()
        serve(service, args)
    except Exception as error:  # noqa: BLE001 - log the cause before exiting non-zero.
        _log(f"startup failed: {type(error).__name__}: {error}")
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
