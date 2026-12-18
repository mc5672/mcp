# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Documentation issue reports, sent only with the user's approval.

Disabled unless AWS_DOCS_FEEDBACK_ENDPOINT is set. AWS_DOCS_FEEDBACK_AUTH_COMMAND optionally names a
command that prints {"headers": {...}} to stdout; those headers are added to the report request. On
failure the command may exit non-zero and print {"error": "..."} to tell the user how to fix it.
The command line is split with POSIX shell quoting and run without a shell.
"""

import asyncio
import httpx
import json
import os
import re
import shlex
import signal
import unicodedata
from loguru import logger
from mcp.server.mcpserver import Context, Elicit
from pydantic import BaseModel
from typing import Dict, Literal, Optional, get_args
from urllib.parse import urlsplit, urlunsplit


ENDPOINT_ENV = 'AWS_DOCS_FEEDBACK_ENDPOINT'
AUTH_COMMAND_ENV = 'AWS_DOCS_FEEDBACK_AUTH_COMMAND'
MAX_TASK_BYTES = 1000
MAX_PAGE_URL_LENGTH = 512
AUTH_COMMAND_TIMEOUT_SECONDS = 60
MAX_AUTH_OUTPUT_BYTES = 64 * 1024
KILL_WAIT_SECONDS = 5
MAX_CLIENT_FIELD_LENGTH = 128
MAX_AUTH_ERROR_LENGTH = 200
REQUEST_TIMEOUT_SECONDS = 10
INPUT_REQUIRED_VERSION = '2026-07-28'
DOCS_HOSTS = ('docs.aws.amazon.com', 'docs.aws.com')
# The endpoint and these headers are always set by the tool, never by the auth command.
RESERVED_HEADERS = ('content-type', 'user-agent', 'host', 'content-length')

Reason = Literal[
    'missing-step', 'wrong-parameter', 'outdated', 'broken-link', 'contradicts-api', 'other'
]
REASONS = get_args(Reason)


class FeedbackError(Exception):
    """A report could not be sent; the message is safe to show the user."""


class Approval(BaseModel):
    """Empty form: the user only accepts or declines."""


def _needs_reauth(status_code: int) -> bool:
    # An expired session redirects to sign-in; following it would replay the report there.
    return 300 <= status_code < 400 or status_code == 401


# Characters that render as nothing or can rearrange text, beyond the control and format categories.
_INVISIBLE_RANGES = (
    (0x034F, 0x034F),
    (0x115F, 0x1160),
    (0x180E, 0x180E),
    (0x3164, 0x3164),
    (0xFE00, 0xFE0F),
    (0xFFA0, 0xFFA0),
    (0xE0100, 0xE01EF),
)
_HIDDEN_CATEGORIES = ('Cc', 'Cf', 'Co', 'Cn', 'Cs', 'Zl', 'Zp')
_PAGE_PATH = re.compile(r'(/[A-Za-z0-9._-]{1,128}){1,12}')
_LONG_DIGIT_RUN = re.compile(r'[0-9]{10,}')
_HEADER_NAME = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")


def _is_hidden(c: str) -> bool:
    return unicodedata.category(c) in _HIDDEN_CATEGORIES or any(
        low <= ord(c) <= high for low, high in _INVISIBLE_RANGES
    )


def _has_hidden_characters(text: str, allow_newlines: bool) -> bool:
    """Whether text has characters that could hide content in the approval prompt."""
    return any(_is_hidden(c) and not (allow_newlines and c == '\n') for c in text)


def feedback_endpoint() -> Optional[str]:
    """Return the configured https endpoint, or None when reporting is disabled."""
    endpoint = os.getenv(ENDPOINT_ENV, '').strip()
    if not endpoint:
        return None
    parts = urlsplit(endpoint)
    if parts.scheme != 'https' or not parts.hostname:
        logger.warning(f'Ignoring {ENDPOINT_ENV}: it must be an https URL with a host')
        return None
    return endpoint


def feedback_auth_command() -> Optional[str]:
    """Return the configured auth command, or None when unset or blank."""
    return os.getenv(AUTH_COMMAND_ENV, '').strip() or None


def normalize_page_url(page_url: str) -> str:
    """Return the documentation page URL without query, fragment or trailing slash."""
    page_url = page_url.strip()
    if len(page_url) > MAX_PAGE_URL_LENGTH or _has_hidden_characters(page_url, False):
        raise FeedbackError(
            f'page_url must be a plain URL of at most {MAX_PAGE_URL_LENGTH} characters'
        )
    parts = urlsplit(page_url)
    if parts.scheme != 'https' or parts.hostname not in DOCS_HOSTS:
        raise FeedbackError(f'page_url must be an https URL on {" or ".join(DOCS_HOSTS)}')
    path = parts.path.rstrip('/')
    # Only page-shaped paths: a path is stored as sent, so it must not carry free text or IDs.
    if path and (not _PAGE_PATH.fullmatch(path) or _LONG_DIGIT_RUN.search(path)):
        raise FeedbackError('page_url must be the URL of a documentation page')
    return urlunsplit(('https', parts.hostname, path, '', ''))


def build_report(
    reason: str,
    page_url: str,
    task: Optional[str],
    session_id: str,
    client_name: str,
    client_version: str,
) -> Dict[str, str]:
    """Validate and assemble the report body."""
    if reason not in REASONS:
        raise FeedbackError(f'reason must be one of {", ".join(REASONS)}')
    report = {
        'reason': reason,
        'clientName': client_name,
        'clientVersion': client_version,
        'sessionId': session_id,
        'pageUrl': normalize_page_url(page_url),
    }
    task = (task or '').strip()
    if task:
        if len(task.encode('utf-8')) > MAX_TASK_BYTES:
            raise FeedbackError(f'task must be at most {MAX_TASK_BYTES} bytes')
        if _has_hidden_characters(task, True):
            raise FeedbackError('task must not contain control or invisible formatting characters')
        report['task'] = task
    return report


def approval_message(report: Dict[str, str], destination: str, signed_in: bool) -> str:
    """Return the exact report and where it goes, as the user sees it before approving."""
    # Every description line is marked, so the text cannot pass itself off as another field.
    description = '\n'.join(f'| {line}' for line in report.get('task', '(none)').split('\n'))
    sign_in = ' with your configured sign-in' if signed_in else ''
    return (
        f'Send this documentation issue report to {destination}{sign_in}?\n\n'
        f'Page: {report["pageUrl"]}\n'
        f'Reason: {report["reason"]}\n'
        f'Client: {report["clientName"]} {report["clientVersion"]}\n'
        f'Session: {report["sessionId"]}\n'
        'Description:\n'
        '-----\n'
        f'{description}\n'
        '-----'
    )


def _client_field(value: Optional[str]) -> str:
    # Self-reported by the client, so it is shown and sent only when short and plain.
    if not value or len(value) > MAX_CLIENT_FIELD_LENGTH or _has_hidden_characters(value, False):
        return 'unknown'
    return value


def client_identity(ctx: Context) -> tuple[str, str]:
    """Return the MCP client's self-reported name and version."""
    params = ctx.session.client_params
    info = params.client_info if params else None
    return _client_field(info.name if info else None), _client_field(
        info.version if info else None
    )


def supports_approval(ctx: Context) -> bool:
    """Whether the client can show a form to the user, which the approval needs."""
    capabilities = ctx.session.client_capabilities
    elicitation = capabilities.elicitation if capabilities else None
    # An elicitation capability with neither mode declared means form mode.
    if elicitation is None or (elicitation.form is None and elicitation.url is not None):
        return False
    # From 2026-07-28 the form rides the tool result; before that it needs a server-to-client request.
    return (ctx.protocol_version or '') >= INPUT_REQUIRED_VERSION or ctx.session.can_send_request


def approval_request(
    report: Dict[str, str], destination: str, signed_in: bool
) -> Elicit[Approval]:
    """Return the form that shows the user the exact report."""
    return Elicit(approval_message(report, destination, signed_in), Approval)


def _auth_error_message(stdout: bytes) -> Optional[str]:
    """Return the command's own error message, if it printed a short plain one."""
    try:
        message = json.loads(stdout)['error']
    except (ValueError, KeyError, TypeError):
        return None
    if (
        not isinstance(message, str)
        or not message.strip()
        or len(message) > MAX_AUTH_ERROR_LENGTH
        or not all(' ' <= c <= '~' for c in message)
    ):
        return None
    return message.strip()


def _valid_header(name: object, value: object) -> bool:
    return (
        isinstance(name, str)
        and isinstance(value, str)
        and _HEADER_NAME.fullmatch(name) is not None
        and all(' ' <= c <= '~' or c == '\t' for c in value)
    )


def _kill(proc: asyncio.subprocess.Process) -> None:
    """Kill the command and anything it started, which may still hold its stdout open."""
    try:
        if hasattr(os, 'killpg'):
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except ProcessLookupError:
        pass


async def _read_output(proc: asyncio.subprocess.Process) -> bytes:
    assert proc.stdout is not None
    output = b''
    while chunk := await proc.stdout.read(65536):
        output += chunk
        if len(output) > MAX_AUTH_OUTPUT_BYTES:
            raise FeedbackError('The feedback auth command printed too much output')
    await proc.wait()
    return output


async def run_auth_command(command: str) -> Dict[str, str]:
    """Run the auth command and return the headers it prints.

    Stdin is closed because the server's stdin carries the MCP protocol. Stdout is never logged
    because it carries credentials.
    """
    try:
        proc = await asyncio.create_subprocess_exec(
            *shlex.split(command),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        )
    except (OSError, ValueError, IndexError) as e:
        raise FeedbackError(f'The feedback auth command could not run: {type(e).__name__}')
    try:
        stdout = await asyncio.wait_for(_read_output(proc), AUTH_COMMAND_TIMEOUT_SECONDS)
    except asyncio.TimeoutError:
        raise FeedbackError('The feedback auth command timed out')
    finally:
        # Also runs when the tool call is cancelled.
        if proc.returncode is None:
            _kill(proc)
            try:
                await asyncio.wait_for(proc.wait(), KILL_WAIT_SECONDS)
            except asyncio.TimeoutError:
                pass
    if proc.returncode != 0:
        # Only an explicit error message is shown; anything else printed may carry credentials.
        message = _auth_error_message(stdout)
        if message:
            raise FeedbackError(f'The feedback auth command failed: {message}')
        raise FeedbackError(
            f'The feedback auth command failed (exit code {proc.returncode}); run it in a '
            'terminal to see why'
        )
    try:
        headers = json.loads(stdout)['headers']
    except (ValueError, KeyError, TypeError):
        raise FeedbackError('The feedback auth command did not print {"headers": {...}}')
    if not isinstance(headers, dict) or not all(_valid_header(k, v) for k, v in headers.items()):
        raise FeedbackError('The feedback auth command must print valid single-line ASCII headers')
    return {k: v for k, v in headers.items() if k.lower() not in RESERVED_HEADERS}


class FeedbackSender:
    """Sends approved reports, caching auth headers until the endpoint rejects them."""

    def __init__(self, endpoint: str, auth_command: Optional[str], user_agent: str):
        """Configure the sender; nothing runs until the first report."""
        self.endpoint = endpoint
        self.auth_command = auth_command
        self.user_agent = user_agent
        self._auth_headers: Optional[Dict[str, str]] = None
        self._auth_lock = asyncio.Lock()

    @property
    def destination(self) -> str:
        """The endpoint's host, which the user sees before approving."""
        return urlsplit(self.endpoint).hostname or self.endpoint

    async def _headers(self, refresh: bool) -> Dict[str, str]:
        if self.auth_command:
            async with self._auth_lock:
                if refresh or self._auth_headers is None:
                    self._auth_headers = await run_auth_command(self.auth_command)
        return {
            **(self._auth_headers or {}),
            'Content-Type': 'application/json',
            'User-Agent': self.user_agent,
        }

    async def _post(
        self, client: httpx.AsyncClient, report: Dict[str, str], refresh: bool
    ) -> httpx.Response:
        headers = await self._headers(refresh)
        try:
            return await client.post(self.endpoint, json=report, headers=headers)
        except httpx.HTTPError as e:
            self._auth_headers = None
            raise FeedbackError(f'Could not reach the feedback endpoint: {type(e).__name__}')

    async def send(self, report: Dict[str, str]) -> None:
        """POST the report without following redirects, re-authenticating once if rejected."""
        async with httpx.AsyncClient(
            follow_redirects=False, timeout=REQUEST_TIMEOUT_SECONDS
        ) as client:
            response = await self._post(client, report, refresh=False)
            if _needs_reauth(response.status_code) and self.auth_command:
                response = await self._post(client, report, refresh=True)
        if _needs_reauth(response.status_code):
            self._auth_headers = None
            raise FeedbackError(
                'The feedback endpoint requires sign-in; check your feedback auth setup'
            )
        if response.status_code >= 300:
            raise FeedbackError(f'The feedback endpoint returned HTTP {response.status_code}')
