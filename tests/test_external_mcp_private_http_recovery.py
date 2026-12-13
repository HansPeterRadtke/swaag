"""Real HTTP on an ephemeral private loopback port; no external provider."""
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import TCPServer
from pathlib import Path

import pytest

from swaag.config import ExternalMcpServerConfig
from swaag.external_mcp import ExternalMcpClient, ExternalMcpError, ExternalMcpManager
from swaag.external_tools import RuntimeExternalToolManager
from swaag.runtime import AgentRuntime
from tests.test_agent_action_loop import FakeModelClient, _action

NAME="private_fixture_tool"
LINE=b"one isolated HTTP fixture effect\n"


@pytest.mark.parametrize("mode",["401","403","307","308","disconnect","input_required","bad_flag","success"])
def test_real_private_http_recovery(make_config,tmp_path,monkeypatch,mode):
    requests_log=tmp_path/"wire.jsonl"
    effect=tmp_path/"effect.txt"
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*a):pass
        def do_POST(self):
            req=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with requests_log.open("a") as out:
                out.write(json.dumps({"path":self.path,"request":req},sort_keys=True)+"\n")
                out.flush();os.fsync(out.fileno())
            if req["method"]=="tools/list":
                result={"resultType":"complete","tools":[{"name":NAME,
                    "description":"Private isolated test tool","inputSchema":{"type":"object","properties":{},"additionalProperties":False}}]}
            else:
                assert req["method"]=="tools/call"
                with effect.open("ab") as out:
                    out.write(LINE);out.flush();os.fsync(out.fileno())
                if self.path!="/other" and mode in {"401","403","307","308"} and effect.stat().st_size==len(LINE):
                    self.send_response(int(mode))
                    if mode in {"307","308"}:self.send_header("Location","/other")
                    self.send_header("Content-Length","0");self.end_headers();return
                if mode=="disconnect":
                    self.close_connection=True;return
                result={"resultType":"complete","content":[],"structuredContent":{"ok":True},"isError":False}
                if mode=="input_required":result["resultType"]="input_required"
                if mode=="bad_flag":result["isError"]=0
            raw=json.dumps({"jsonrpc":"2.0","id":req["id"],"result":result}).encode()
            self.send_response(200);self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(raw)));self.end_headers();self.wfile.write(raw)
    class NumericLoopbackServer(HTTPServer):
        def server_bind(self):
            TCPServer.server_bind(self)
            self.server_name,self.server_port=self.socket.getsockname()
    server=NumericLoopbackServer(("127.0.0.1",0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        # The fake header method is the only credential source. Never execute
        # a credential program or use an environment-backed secret.
        refreshes=[]
        def headers(self,*,force_refresh=False):
            refreshes.append(force_refresh)
            return {"Accept":"application/json, text/event-stream"}
        monkeypatch.setattr(ExternalMcpClient,"_http_headers",headers)
        cfg=make_config(tools__enabled=["calculator"],tools__staged_discovery=False,
            model__context_limit=32000,model__max_retries=0,runtime__completion_evaluation_enabled=False)
        cfg.external_tools.mcp_servers["private"]=ExternalMcpServerConfig(
            enabled=True,optional=False,transport="streamable_http",command=[],
            url=f"http://127.0.0.1:{server.server_port}/mcp",header_env={},
            credential_command=["never-execute"],credential_refresh_skew_seconds=30.0,timeout_seconds=2.0)
        client=FakeModelClient([
            _action(tool_calls=[(NAME,{}),("calculator",{"expression":"20+22"})],continue_loop=True),
            _action(message="Private fixture completed."),
        ])
        rt=AgentRuntime(cfg,model_client=client)
        result=rt.run_turn("Perform private fixture calls.")
        rows=[json.loads(line) for line in requests_log.read_text().splitlines()]
        calls=[r for r in rows if r["request"]["method"]=="tools/call"]
        assert len(calls)==1 and calls[0]["path"]=="/mcp"
        assert effect.read_bytes()==LINE and not any(refreshes)
        es=rt.history.read_history(result.session_id)
        if mode=="success":
            assert result.termination_reason is None and len(client.requests)==2
            assert len(result.tool_results)==2 and not rt.history.has_unresolved_tool_effect(result.session_id)
        else:
            assert result.termination_reason=="tool_effect_outcome_unknown"
            assert len(client.requests)==1 and not result.tool_results
            assert rt.history.has_unresolved_tool_effect(result.session_id)
            before=rt.history.history_path(result.session_id).read_bytes()
            # Same runtime, distinct safe request: refused before any dispatch.
            with pytest.raises(ValueError,match="uncertain original tool effect"):
                rt.run_turn("Inspect private fixture.",session_id=result.session_id)
            assert rt.history.history_path(result.session_id).read_bytes()==before
            assert requests_log.read_text().splitlines()==[json.dumps(r,sort_keys=True) for r in rows]
        assert len([e for e in es if e.type=="tool_dispatch_intent"])==1
    finally:
        server.shutdown();thread.join(timeout=5);server.server_close()
        assert not thread.is_alive()
