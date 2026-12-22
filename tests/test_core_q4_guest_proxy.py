import importlib.util, json, threading
from pathlib import Path
from urllib.request import Request, urlopen

P=Path(__file__).parents[1]/'scripts/core_q4_guest_proxy.py'
spec=importlib.util.spec_from_file_location('guest_proxy',P); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
class R:
    status_code=200; text='{"ok":true}'
    def raise_for_status(self): pass
    def close(self): pass
class Stream:
    status_code=200
    def open(self): pass
    def raise_for_status(self): pass
    def iter_lines(self): yield b"data: {\"ok\":true}"
    def close(self): pass
class T:
    def __init__(self): self.calls=[]
    def request(self,c,method,url,**kw): self.calls.append((method,url,kw)); return R()
    def stream(self,c,url,payload,**kw): self.calls.append(('GEN',url,payload,kw)); return Stream()
def run_once(path, method='GET', body=None):
    s=m.http.server.ThreadingHTTPServer(('127.0.0.1',0),m.Handler); s.transport=T(); s.config=object(); s.metadata_timeout=3; s.generation_timeout=7
    t=threading.Thread(target=s.handle_request); t.start()
    data=None if body is None else json.dumps(body).encode()
    req=Request(f'http://127.0.0.1:{s.server_port}{path}',data=data,method=method,headers={'Content-Type':'application/json'})
    try:
        with urlopen(req,timeout=2) as r: result=(r.status,r.read())
    finally: t.join(); s.server_close()
    return result,s.transport.calls
def test_metadata_has_no_credential_and_fixed_route():
    (status,data),calls=run_once('/v1/models')
    assert status==200 and data==b'{"ok":true}'
    assert calls==[('GET',m.BASE+'/v1/models',{'json':None,'timeout':3})]
def test_generation_uses_booked_transport_not_guest_credential():
    (status,_),calls=run_once('/v1/chat/completions','POST',{'model':'qwen38-q4-default','messages':[]})
    assert status==200 and calls[0][0]=='GEN' and calls[0][1]==m.BASE+'/v1/chat/completions'
    assert calls[0][3]['timeout']==7
def test_query_route_refused():
    import urllib.error
    try: run_once('/v1/models?x=1')
    except urllib.error.HTTPError as e: assert e.code==403
    else: raise AssertionError('query accepted')
def test_versioned_tokenize_maps_to_backend_route():
    (status,_),calls=run_once('/v1/tokenize','POST',{'content':'hi'})
    assert status==200
    assert calls==[('POST',m.BASE+'/tokenize',{'json':{'content':'hi'},'timeout':3})]


def test_transient_model_read_retries_once_with_smaller_budget():
    from unittest.mock import Mock, patch
    server = Mock(metadata_timeout=8)
    err = m.ModelQ4MetadataError(method="GET", path="/v1/models", reason_code="transport_connection_interrupted")
    server.transport.request.side_effect = [err, R()]
    with patch.object(m.time, "sleep"):
        assert m.metadata(server, "GET", "/v1/models", None).status_code == 200
    assert server.transport.request.call_count == 2
    assert server.transport.request.call_args.kwargs["timeout"] < 8


def test_no_retry_of_post_denial_or_exhausted_budget():
    from unittest.mock import Mock
    import pytest
    for method, path, reason, budget in [
        ("POST", "/tokenize", "transport_timeout", 30),
        ("GET", "/v1/models", "service_http_refused", 30),
        ("GET", "/v1/models", "active_booking_required", 30),
        ("GET", "/v1/models", "transport_timeout", 1),
    ]:
        server = Mock(metadata_timeout=budget)
        server.transport.request.side_effect = m.ModelQ4MetadataError(
            method=method, path=path, reason_code=reason)
        with pytest.raises(m.ModelQ4MetadataError):
            m.metadata(server, method, path, None)
        assert server.transport.request.call_count == 1
