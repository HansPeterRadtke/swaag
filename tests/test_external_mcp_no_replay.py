"""Transport policy with exact synthetic responses; no actual network."""
import json
from unittest.mock import Mock

import pytest
import requests

from swaag.config import ExternalMcpServerConfig
from swaag.external_mcp import ExternalMcpClient, ExternalMcpError


def client_for():
    return ExternalMcpClient("private-fixture", ExternalMcpServerConfig(
        enabled=True, optional=False, transport="streamable_http", command=[],
        url="http://127.0.0.1:1/mcp", header_env={}, credential_command=["never-execute"],
        credential_refresh_skew_seconds=30.0, timeout_seconds=2.0))


def response(status, request, result=None):
    r=requests.Response()
    r.status_code=status
    r.headers["content-type"]="application/json"
    r._content=json.dumps({"jsonrpc":"2.0","id":request["id"],
        "result":result if result is not None else {"content":[],"isError":False}}).encode()
    return r


@pytest.mark.parametrize("status",[401,403,307,308])
def test_effectful_http_status_never_replays(monkeypatch,status):
    c=client_for();headers=[];calls=[]
    def hdr(*,force_refresh=False):
        headers.append(force_refresh);return {"Accept":"application/json"}
    def post(url,**kwargs):
        calls.append(kwargs)
        # A second authorization retry would receive a successful reply;
        # it must not occur.
        return response(status if len(calls)==1 else 200,kwargs["json"])
    monkeypatch.setattr(c,"_http_headers",hdr)
    monkeypatch.setattr(requests,"post",post)
    with pytest.raises(ExternalMcpError) as e:
        c.call_tool("fixture",{})
    assert e.value.evidence["http_status"]==status
    assert e.value.evidence["automatic_tool_replay_suppressed"] is True
    assert len(calls)==1 and headers==[False]
    assert calls[0]["allow_redirects"] is False


def test_discovery_401_refresh_once_without_redirect(monkeypatch):
    c=client_for();headers=[];calls=[]
    def hdr(*,force_refresh=False):
        headers.append(force_refresh);return {}
    def post(url,**kwargs):
        calls.append(kwargs)
        return response(401 if len(calls)==1 else 200,kwargs["json"],{"tools":[]})
    monkeypatch.setattr(c,"_http_headers",hdr);monkeypatch.setattr(requests,"post",post)
    assert c.list_tools()==()
    assert headers==[False,True] and len(calls)==2
    assert calls[0]["json"]==calls[1]["json"]
    assert all(x["allow_redirects"] is False for x in calls)


def test_discovery_403_refused_without_refresh(monkeypatch):
    c=client_for();headers=[];calls=[]
    def hdr(*,force_refresh=False):
        headers.append(force_refresh);return {}
    def post(url,**kwargs):
        calls.append(kwargs);return response(403,kwargs["json"])
    monkeypatch.setattr(c,"_http_headers",hdr);monkeypatch.setattr(requests,"post",post)
    with pytest.raises(ExternalMcpError):c.list_tools()
    assert headers==[False] and len(calls)==1


@pytest.mark.parametrize("result",[
    {"resultType":"input_required","content":[]},
    {"resultType":"partial","content":[]},
    {"content":{}},{"content":[1]},{"structuredContent":"not object"},
    {"isError":0},{"isError":"false"},
])
def test_invalid_tool_wire_result_is_not_success(monkeypatch,result):
    c=client_for()
    monkeypatch.setattr(c,"request",lambda *a,**k:result)
    with pytest.raises(ExternalMcpError):c.call_tool("fixture",{})


@pytest.mark.parametrize("result",[{"content":[],"isError":False},{"resultType":"complete","content":[],
    "structuredContent":{"ok":True},"isError":False},{"content":[],"isError":True}])
def test_valid_complete_and_explicit_error_receipts_preserved(monkeypatch,result):
    c=client_for();monkeypatch.setattr(c,"request",lambda *a,**k:result)
    r=c.call_tool("fixture",{})
    assert r.raw_result==result and r.is_error==result["isError"]


@pytest.mark.parametrize("invalid",[
    {"result":{},"error":{"code":-1}},{"result":{},"error":"invalid"},
    {"result":{},"error":None},
])
def test_ambiguous_envelope_refused(monkeypatch,invalid):
    c=client_for()
    monkeypatch.setattr(c,"_http_request",lambda request:{"jsonrpc":"2.0","id":request["id"],**invalid})
    with pytest.raises(ExternalMcpError):c.call_tool("fixture",{})
