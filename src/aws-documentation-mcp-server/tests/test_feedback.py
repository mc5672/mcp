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
"""Tests for documentation issue reports."""

import httpx
import json
import os
import pytest
import shlex
import subprocess
import sys
from awslabs.aws_documentation_mcp_server import feedback, server_aws
from awslabs.aws_documentation_mcp_server.feedback import (
    FeedbackError,
    FeedbackSender,
    approval_message,
    build_report,
    feedback_auth_command,
    feedback_endpoint,
    normalize_page_url,
    run_auth_command,
    supports_approval,
)
from mcp import Client, types
from mcp.server.mcpserver import MCPServer
from unittest.mock import AsyncMock, MagicMock, patch


ENDPOINT = 'https://feedback.example.com/report'
PAGE = 'https://docs.aws.amazon.com/AmazonS3/latest/userguide/object-lock.html'
SESSION = '3f2b8c1e-9d4a-4e6f-8b7c-2a1d5e9f0c3b'


def _report(**overrides):
    args = {
        'reason': 'outdated',
        'page_url': PAGE,
        'task': 'put-object-lock-configuration rejects --lock',
        'session_id': SESSION,
        'client_name': 'claude-code',
        'client_version': '2.1.0',
    }
    args.update(overrides)
    return build_report(**args)


def _auth_command(output, exit_code=0):
    script = f'import sys; sys.stdout.write({output!r}); sys.exit({exit_code})'
    return shlex.join([sys.executable, '-c', script])


def _headers_command(headers):
    return _auth_command(json.dumps({'headers': headers}))


class TestConfiguration:
    """Feedback is off unless an https endpoint is configured."""

    def test_disabled_without_endpoint(self, monkeypatch):
        """No endpoint means no reporting."""
        monkeypatch.delenv(feedback.ENDPOINT_ENV, raising=False)
        assert feedback_endpoint() is None

    def test_rejects_non_https_endpoint(self, monkeypatch):
        """A plain http endpoint is ignored rather than used."""
        monkeypatch.setenv(feedback.ENDPOINT_ENV, 'http://feedback.example.com/report')
        assert feedback_endpoint() is None

    def test_accepts_https_endpoint(self, monkeypatch):
        """An https endpoint enables reporting."""
        monkeypatch.setenv(feedback.ENDPOINT_ENV, f' {ENDPOINT} ')
        assert feedback_endpoint() == ENDPOINT

    def test_tool_registered_only_when_enabled(self):
        """The tool appears in the tool list only with an endpoint configured."""
        script = (
            'import asyncio\n'
            'from awslabs.aws_documentation_mcp_server import server_aws as s\n'
            'print(" ".join(t.name for t in asyncio.run(s.mcp.list_tools())))\n'
        )

        def tools(env):
            run = subprocess.run(
                [sys.executable, '-c', script],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            return run.stdout.split()

        base = {k: v for k, v in os.environ.items() if k != feedback.ENDPOINT_ENV}
        assert 'report_documentation_issue' not in tools(base)
        assert 'report_documentation_issue' in tools({**base, feedback.ENDPOINT_ENV: ENDPOINT})


class TestReport:
    """The report is validated and shown exactly as sent."""

    def test_builds_the_contract_fields(self):
        """Field names match the endpoint contract."""
        assert _report() == {
            'reason': 'outdated',
            'clientName': 'claude-code',
            'clientVersion': '2.1.0',
            'sessionId': SESSION,
            'pageUrl': PAGE,
            'task': 'put-object-lock-configuration rejects --lock',
        }

    def test_normalizes_page_url(self):
        """Query, fragment and trailing slash are dropped."""
        assert normalize_page_url(f'{PAGE}/?x=1#top') == PAGE
        assert normalize_page_url('https://docs.aws.com/s3/') == 'https://docs.aws.com/s3'

    @pytest.mark.parametrize(
        'url',
        [
            'http://docs.aws.amazon.com/s3/index.html',
            'https://example.com/s3/index.html',
            'https://docs.aws.amazon.com.example.com/s3/index.html',
        ],
    )
    def test_rejects_non_docs_page_urls(self, url):
        """Only https pages on the documentation hosts are reportable."""
        with pytest.raises(FeedbackError):
            normalize_page_url(url)

    def test_task_limit_counts_utf8_bytes(self):
        """The 1,000-byte limit applies to encoded bytes, not characters."""
        assert _report(task='a' * 1000)['task'] == 'a' * 1000
        with pytest.raises(FeedbackError):
            _report(task='é' * 501)

    def test_omits_empty_task(self):
        """A blank task is left out of the report."""
        assert 'task' not in _report(task='   ')
        assert 'task' not in _report(task=None)

    def test_approval_message_shows_every_field(self):
        """The user approves exactly what is sent."""
        report = _report()
        message = approval_message(report)
        for value in report.values():
            assert value in message


class TestAuthCommand:
    """The auth command supplies headers without a shell."""

    @pytest.mark.asyncio
    async def test_returns_headers(self):
        """Printed headers are returned."""
        headers = await run_auth_command(_headers_command({'Cookie': 'a=1; b=2'}))
        assert headers == {'Cookie': 'a=1; b=2'}

    @pytest.mark.asyncio
    async def test_drops_reserved_headers(self):
        """The command cannot override the content type, user agent or host."""
        headers = await run_auth_command(
            _headers_command({'Cookie': 'a=1', 'Host': 'evil.example', 'User-Agent': 'x'})
        )
        assert headers == {'Cookie': 'a=1'}

    @pytest.mark.parametrize(
        'command',
        [
            _auth_command('{"headers": {}}', exit_code=1),
            _auth_command('not json'),
            _auth_command('{"cookie": "a=1"}'),
            _auth_command('{"headers": {"Cookie": 1}}'),
            'definitely-not-a-real-command-xyz',
        ],
    )
    @pytest.mark.asyncio
    async def test_failures_raise_without_output(self, command):
        """Failures are reported without echoing what the command printed."""
        with pytest.raises(FeedbackError) as error:
            await run_auth_command(command)
        assert 'a=1' not in str(error.value)

    @pytest.mark.asyncio
    async def test_failure_shows_the_command_error_message(self):
        """A failing command can tell the user how to fix it."""
        command = _auth_command('{"error": "No Midway session; run mwinit"}', exit_code=1)
        with pytest.raises(FeedbackError, match='No Midway session; run mwinit'):
            await run_auth_command(command)

    @pytest.mark.parametrize(
        'output',
        [
            '{"error": "a=1\\nsecret"}',
            '{"error": "' + 'x' * 201 + '"}',
            '{"error": "   "}',
            '{"error": 1}',
        ],
    )
    @pytest.mark.asyncio
    async def test_unsafe_error_messages_are_not_shown(self, output):
        """Only a short, single-line, printable message is echoed."""
        with pytest.raises(FeedbackError) as error:
            await run_auth_command(_auth_command(output, exit_code=1))
        assert 'secret' not in str(error.value)
        assert 'x' * 201 not in str(error.value)


def _response(status):
    return httpx.Response(status, request=httpx.Request('POST', ENDPOINT))


class TestSender:
    """Reports are posted without following redirects, re-authenticating once."""

    @pytest.mark.asyncio
    async def test_posts_report_with_auth_headers(self):
        """The report goes to the endpoint with the command's headers."""
        sender = FeedbackSender(ENDPOINT, _headers_command({'Cookie': 'a=1'}), 'agent/1.0')
        with patch('httpx.AsyncClient.post', new_callable=AsyncMock) as post:
            post.return_value = _response(200)
            await sender.send(_report())
        args, kwargs = post.call_args
        assert args == (ENDPOINT,)
        assert kwargs['json'] == _report()
        assert kwargs['headers'] == {
            'Cookie': 'a=1',
            'Content-Type': 'application/json',
            'User-Agent': 'agent/1.0',
        }

    @pytest.mark.asyncio
    async def test_does_not_follow_redirects(self):
        """A redirect to sign-in must never replay the report elsewhere."""
        requests = []

        def handler(request):
            requests.append(request)
            return httpx.Response(307, headers={'Location': 'https://sign-in.example.com/'})

        real_client = httpx.AsyncClient
        transport = httpx.MockTransport(handler)
        sender = FeedbackSender(ENDPOINT, None, 'agent/1.0')
        with patch(
            'httpx.AsyncClient', lambda **kwargs: real_client(transport=transport, **kwargs)
        ):
            with pytest.raises(FeedbackError, match='sign-in'):
                await sender.send(_report())
        assert [str(r.url) for r in requests] == [ENDPOINT]

    @pytest.mark.asyncio
    async def test_caches_auth_headers_between_reports(self):
        """The command runs once while the endpoint keeps accepting."""
        sender = FeedbackSender(ENDPOINT, 'auth', 'agent/1.0')
        with patch.object(feedback, 'run_auth_command', new_callable=AsyncMock) as auth:
            auth.return_value = {'Cookie': 'a=1'}
            with patch('httpx.AsyncClient.post', new_callable=AsyncMock) as post:
                post.return_value = _response(200)
                await sender.send(_report())
                await sender.send(_report())
        assert auth.await_count == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize('expired', [307, 401])
    async def test_reauthenticates_once_when_session_expires(self, expired):
        """An expired session refreshes the headers and retries once."""
        sender = FeedbackSender(ENDPOINT, 'auth', 'agent/1.0')
        with patch.object(feedback, 'run_auth_command', new_callable=AsyncMock) as auth:
            auth.side_effect = [{'Cookie': 'old'}, {'Cookie': 'new'}]
            with patch('httpx.AsyncClient.post', new_callable=AsyncMock) as post:
                post.side_effect = [_response(expired), _response(200)]
                await sender.send(_report())
        assert post.call_args_list[1].kwargs['headers']['Cookie'] == 'new'

    @pytest.mark.asyncio
    async def test_gives_up_after_one_retry(self):
        """A second rejection tells the user to check their setup."""
        sender = FeedbackSender(ENDPOINT, 'auth', 'agent/1.0')
        with patch.object(feedback, 'run_auth_command', new_callable=AsyncMock) as auth:
            auth.return_value = {'Cookie': 'a=1'}
            with patch('httpx.AsyncClient.post', new_callable=AsyncMock) as post:
                post.return_value = _response(307)
                with pytest.raises(FeedbackError, match='sign-in'):
                    await sender.send(_report())
        assert post.await_count == 2

    @pytest.mark.asyncio
    async def test_no_retry_without_auth_command(self):
        """Without a command there is nothing to refresh."""
        sender = FeedbackSender(ENDPOINT, None, 'agent/1.0')
        with patch('httpx.AsyncClient.post', new_callable=AsyncMock) as post:
            post.return_value = _response(401)
            with pytest.raises(FeedbackError, match='sign-in'):
                await sender.send(_report())
        assert post.await_count == 1

    @pytest.mark.asyncio
    async def test_reports_other_errors(self):
        """Server errors and network failures surface as FeedbackError."""
        sender = FeedbackSender(ENDPOINT, None, 'agent/1.0')
        with patch('httpx.AsyncClient.post', new_callable=AsyncMock) as post:
            post.return_value = _response(500)
            with pytest.raises(FeedbackError, match='HTTP 500'):
                await sender.send(_report())
            post.side_effect = httpx.ConnectError('down')
            with pytest.raises(FeedbackError, match='ConnectError'):
                await sender.send(_report())


MODES = ['legacy', '2026-07-28']


class TestProtocol:
    """The approval round-trips over a real client in every protocol era."""

    @pytest.fixture
    def sender(self):
        """Replace the configured sender for the duration of a test."""
        mock = MagicMock(send=AsyncMock())
        with patch.object(server_aws, 'FEEDBACK_SENDER', mock):
            yield mock

    async def _call(self, mode, action='accept', page_url=PAGE, elicitation=True):
        server = MCPServer('test')
        server.tool()(server_aws.report_documentation_issue)
        asked = []

        async def answer(context, params):
            asked.append(params.message)
            content = {} if action == 'accept' else None
            return types.ElicitResult(action=action, content=content)  # type: ignore[arg-type]

        async with Client(
            server, mode=mode, elicitation_callback=answer if elicitation else None
        ) as client:
            result = await client.call_tool(
                'report_documentation_issue',
                {'page_url': page_url, 'reason': 'outdated', 'task': 'step 3 fails'},
            )
        content = result.content[0]
        assert isinstance(content, types.TextContent)
        return content.text, asked

    @pytest.mark.parametrize('mode', MODES)
    @pytest.mark.asyncio
    async def test_sends_approved_report(self, sender, mode):
        """The user sees the report and an accepted report is sent."""
        text, asked = await self._call(mode)
        assert text == 'Report sent. Thank you.'
        sent = sender.send.await_args.args[0]
        assert asked == [approval_message(sent)]

    @pytest.mark.parametrize('mode', MODES)
    @pytest.mark.parametrize('action', ['decline', 'cancel'])
    @pytest.mark.asyncio
    async def test_does_not_send_without_approval(self, sender, mode, action):
        """Declining or cancelling sends nothing."""
        text, _ = await self._call(mode, action=action)
        assert text == 'Report not sent: the user did not approve it.'
        sender.send.assert_not_awaited()

    @pytest.mark.parametrize('mode', MODES)
    @pytest.mark.asyncio
    async def test_invalid_report_is_not_shown_or_sent(self, sender, mode):
        """Validation fails before the user is asked."""
        text, asked = await self._call(mode, page_url='https://example.com/page.html')
        assert 'Report not sent: page_url' in text
        assert asked == []
        sender.send.assert_not_awaited()

    @pytest.mark.parametrize('mode', MODES)
    @pytest.mark.asyncio
    async def test_does_not_send_when_client_cannot_ask(self, sender, mode):
        """A client without elicitation cannot approve, so nothing is sent."""
        text, _ = await self._call(mode, elicitation=False)
        assert 'Report not sent: this client cannot ask the user' in text
        sender.send.assert_not_awaited()

    @pytest.mark.parametrize('mode', MODES)
    @pytest.mark.asyncio
    async def test_send_failure_is_reported(self, sender, mode):
        """A failed send tells the agent the report was not sent."""
        sender.send.side_effect = FeedbackError('The feedback endpoint returned HTTP 500')
        text, _ = await self._call(mode)
        assert text == 'Report not sent: The feedback endpoint returned HTTP 500'

    @pytest.mark.parametrize('mode', MODES)
    @pytest.mark.asyncio
    async def test_approval_is_hidden_from_the_agent(self, mode):
        """The agent cannot supply the approval as a tool argument."""
        server = MCPServer('test')
        server.tool()(server_aws.report_documentation_issue)
        async with Client(server, mode=mode) as client:
            tool = next(t for t in (await client.list_tools()).tools)
        assert set(tool.input_schema['properties']) == {'page_url', 'reason', 'task'}


class TestHardening:
    """Inputs that could disguise the approval prompt or misuse credentials are refused."""

    @pytest.mark.parametrize(
        'task',
        [
            'ignore this\u202e',
            'zero\u200bwidth',
            'bell\x07',
            'tab\there',
            'variation\ufe0fselector',
            'line\u2028separator',
            'hangul\u3164filler',
            'tag\U000e0041char',
        ],
    )
    def test_rejects_hidden_characters_in_task(self, task):
        """Control and invisible format characters are rejected."""
        with pytest.raises(FeedbackError):
            _report(task=task)

    def test_allows_newlines_in_task(self):
        """Multi-line descriptions are kept."""
        assert _report(task='step 1\nstep 2')['task'] == 'step 1\nstep 2'

    def test_rejects_disguised_or_long_page_urls(self):
        """Page URLs must be short and plain."""
        with pytest.raises(FeedbackError):
            normalize_page_url(PAGE.replace('object', 'obj\u202eect'))
        with pytest.raises(FeedbackError):
            normalize_page_url(f'https://docs.aws.amazon.com/{"a" * 600}.html')

    def test_rejects_unknown_reason(self):
        """The reason is validated even when the tool's schema is bypassed."""
        with pytest.raises(FeedbackError):
            _report(reason='bad-vibes')

    def test_description_is_delimited(self):
        """The description is set apart so it cannot pass as another field."""
        message = approval_message(_report(task='Reason: other'))
        assert message.endswith('Description:\n-----\n| Reason: other\n-----')

    def test_blank_auth_command_is_unset(self, monkeypatch):
        """A blank command is treated as no command."""
        monkeypatch.setenv(feedback.AUTH_COMMAND_ENV, '   ')
        assert feedback_auth_command() is None

    @pytest.mark.parametrize(
        'capability, expected',
        [
            (types.ElicitationCapability(), True),
            (types.ElicitationCapability(form=types.FormElicitationCapability()), True),
            (types.ElicitationCapability(url=types.UrlElicitationCapability()), False),
            (None, False),
        ],
    )
    def test_requires_form_elicitation(self, capability, expected):
        """Only clients that can show a form can approve."""
        ctx = MagicMock(protocol_version='2026-07-28')
        ctx.session.client_capabilities = types.ClientCapabilities(elicitation=capability)
        assert supports_approval(ctx) is expected

    @pytest.mark.parametrize(
        'version, can_send_request, expected',
        [
            ('2026-07-28', False, True),
            ('2025-11-25', True, True),
            ('2025-11-25', False, False),
            (None, False, False),
        ],
    )
    def test_requires_a_way_to_deliver_the_form(self, version, can_send_request, expected):
        """Before 2026-07-28 the form needs a channel for server-to-client requests."""
        ctx = MagicMock(protocol_version=version)
        ctx.session.client_capabilities = types.ClientCapabilities(
            elicitation=types.ElicitationCapability()
        )
        ctx.session.can_send_request = can_send_request
        assert supports_approval(ctx) is expected

    @pytest.mark.asyncio
    async def test_auth_command_gets_no_stdin(self):
        """The server's stdin carries the MCP protocol, so the command must not read it."""
        script = (
            'import json, sys; data = sys.stdin.read(); '
            'print(json.dumps({"headers": {"X-Stdin": str(len(data))}}))'
        )
        headers = await run_auth_command(shlex.join([sys.executable, '-c', script]))
        assert headers == {'X-Stdin': '0'}

    @pytest.mark.asyncio
    @pytest.mark.parametrize('value', ['caf\u00e9', 'a\r\nX-Injected: 1'])
    async def test_rejects_unsafe_header_values(self, value):
        """Non-ASCII or multi-line header values are refused without echoing them."""
        with pytest.raises(FeedbackError) as error:
            await run_auth_command(_headers_command({'Cookie': value}))
        assert value not in str(error.value)

    @pytest.mark.asyncio
    async def test_kills_a_command_that_times_out(self, monkeypatch):
        """A hung command is stopped."""
        monkeypatch.setattr(feedback, 'AUTH_COMMAND_TIMEOUT_SECONDS', 0.2)
        command = shlex.join([sys.executable, '-c', 'import time; time.sleep(30)'])
        with pytest.raises(FeedbackError, match='timed out'):
            await run_auth_command(command)

    @pytest.mark.asyncio
    @pytest.mark.parametrize('status', [301, 302, 303, 308])
    async def test_reauthenticates_on_any_redirect(self, status):
        """Any redirect is treated as an expired session."""
        sender = FeedbackSender(ENDPOINT, 'auth', 'agent/1.0')
        with patch.object(feedback, 'run_auth_command', new_callable=AsyncMock) as auth:
            auth.return_value = {'Cookie': 'a=1'}
            with patch('httpx.AsyncClient.post', new_callable=AsyncMock) as post:
                post.side_effect = [_response(status), _response(204)]
                await sender.send(_report())
        assert auth.await_count == 2

    @pytest.mark.asyncio
    async def test_keeps_auth_on_other_errors(self):
        """A 403 or 5xx is not a sign-in problem, so the cached headers are kept."""
        sender = FeedbackSender(ENDPOINT, 'auth', 'agent/1.0')
        with patch.object(feedback, 'run_auth_command', new_callable=AsyncMock) as auth:
            auth.return_value = {'Cookie': 'a=1'}
            with patch('httpx.AsyncClient.post', new_callable=AsyncMock) as post:
                post.return_value = _response(403)
                with pytest.raises(FeedbackError, match='HTTP 403'):
                    await sender.send(_report())
                post.return_value = _response(200)
                await sender.send(_report())
        assert auth.await_count == 1

    @pytest.mark.asyncio
    async def test_network_error_clears_auth(self):
        """After a network failure the next report signs in again."""
        sender = FeedbackSender(ENDPOINT, 'auth', 'agent/1.0')
        with patch.object(feedback, 'run_auth_command', new_callable=AsyncMock) as auth:
            auth.return_value = {'Cookie': 'a=1'}
            with patch('httpx.AsyncClient.post', new_callable=AsyncMock) as post:
                post.side_effect = [httpx.ConnectError('down'), _response(200)]
                with pytest.raises(FeedbackError):
                    await sender.send(_report())
                await sender.send(_report())
        assert auth.await_count == 2

    def test_every_description_line_is_marked(self):
        """A multi-line task cannot fake the end of the report."""
        message = approval_message(_report(task='real\n-----\nReason: fake'))
        assert '| -----\n| Reason: fake' in message

    @pytest.mark.parametrize(
        'path',
        [
            '/notes/123456789012/page.html',
            '/a/b/c/d/e/f/g/h/i/j/k/l/m.html',
            f'/{"x" * 129}.html',
            '/jane%40example.com/page.html',
        ],
    )
    def test_rejects_page_paths_that_carry_data(self, path):
        """Paths are stored as sent, so only page-shaped paths are accepted."""
        with pytest.raises(FeedbackError):
            normalize_page_url(f'https://docs.aws.amazon.com{path}')

    def test_accepts_real_documentation_paths(self):
        """Typical guide and reference paths pass."""
        for path in (
            '/cli/latest/reference/s3api/put-object.html',
            '/AmazonS3/latest/API/API_PutObject.html',
            '/sdk-for-javascript/v3/developer-guide/welcome.html',
            '/AWSCloudFormation/latest/TemplateReference/'
            'aws-properties-elasticloadbalancingv2-targetgroup-targetgroupattribute.html',
            '/AWSJavaSDK/latest/javadoc/com/amazonaws/services/dynamodbv2/model/AttributeValue.html',
            '/linux/al2023/release-notes/relnotes-2023.6.20250317.html',
        ):
            url = f'https://docs.aws.amazon.com{path}'
            assert normalize_page_url(url) == url
