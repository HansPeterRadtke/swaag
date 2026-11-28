"""Strict provider-generated native function tool-call identity boundaries."""
from __future__ import annotations

import hashlib
import json

import pytest

from swaag.native_tool_protocol import NativeToolCallAccumulator,NativeToolCallProtocolError


def _chunk(*calls, choice=0):
    return {'choices':[{'index':choice,'delta':{'tool_calls':list(calls)},'finish_reason':None}]}


def test_interleaved_two_real_native_indexed_tool_calls_preserve_provider_generated_ids():
    stream=NativeToolCallAccumulator()
    for item in (
        _chunk({'index':0,'id':'call_authoritative_A07','type':'function',
                'function':{'name':'python_source_structure','arguments':'{"path":"tests/'}},
               {'index':1,'id':'call_authoritative_B08','type':'function',
                'function':{'name':'calculator','arguments':'{"expression":"11 +'}},
        ),
        _chunk({'index':1,'function':{'arguments':' 3"}'}}),
        _chunk({'index':0,'function':{'arguments':'test_native_tool_protocol.py"}'}}),
    ):
        stream.add(item)
    assert stream.saw_any
    finalized=stream.finish()
    assert len(finalized)==2
    frames = stream.validated_native_fragments
    assert len(frames)==4
    assert frames[0]['id']=='call_authoritative_A07'
    assert frames[0]['function']['arguments']=='{"path":"tests/'
    assert frames[-1]['function']['arguments']=='test_native_tool_protocol.py"}'
    # External mutation of a returned metadata projection must not rewrite
    # the original accepted stream evidence.
    copy=dict(frames[0]);copy['function']['arguments']='tampered external view'
    assert stream.validated_native_fragments[0]['function']['arguments']=='{"path":"tests/'
    assert finalized[0].provider_call_id=='call_authoritative_A07'
    assert finalized[1].provider_call_id=='call_authoritative_B08'
    assert [x.function_name for x in finalized]==['python_source_structure','calculator']
    assert finalized[0].arguments=={'path':'tests/test_native_tool_protocol.py'}
    assert finalized[1].arguments=={'expression':'11 + 3'}
    assert finalized[0].argument_json=='{"path":"tests/test_native_tool_protocol.py"}'
    m=finalized[0].bounded_metadata()
    assert m['provider_call_id']=='call_authoritative_A07'
    assert m['argument_sha256']==hashlib.sha256(finalized[0].argument_json.encode()).hexdigest()
    assert 'tests/test_native_tool_protocol.py' not in str(m)


def test_native_openai_nonstream_message_parses_without_inventing_missing_ids():
    raw={'choices':[{'index':0,'message':{'tool_calls':[
        {'index':0,'id':'call_native_123','type':'function',
         'function':{'name':'calculator','arguments':'{"expression":"2+2"}'}}
    ]}}]}
    a=NativeToolCallAccumulator();a.add(raw)
    assert a.finish()[0].arguments=={'expression':'2+2'}


def test_repeated_consistent_provider_call_identity_in_multiple_chunks_is_valid():
    a=NativeToolCallAccumulator()
    a.add(_chunk({'index':0,'id':'call_same','type':'function',
                  'function':{'name':'calculator','arguments':'{"a":'}}))
    a.add(_chunk({'index':0,'id':'call_same','function':{'name':'calculator','arguments':'1}'}}))
    assert a.finish()[0].arguments=={'a':1}


@pytest.mark.parametrize('item',[
    _chunk({'index':True,'id':'call_bad','function':{'name':'calculator','arguments':'{}'}}),
    _chunk({'index':-1,'id':'call_bad','function':{'name':'calculator','arguments':'{}'}}),
    _chunk({'index':100,'id':'call_bad','function':{'name':'calculator','arguments':'{}'}}),
    _chunk({'index':0,'id':'call bad spaces','function':{'name':'calculator','arguments':'{}'}}),
    _chunk({'index':0,'id':'call_1','type':'file_search','function':{'name':'calculator','arguments':'{}'}}),
    _chunk({'index':0,'id':'call_1','function':{'name':'calculator; rm /','arguments':'{}'}}),
    _chunk({'index':0,'id':'call_1','function':{'name':'calculator','arguments':{}}}),
    _chunk({'index':0,'id':42,'function':{'name':'calculator','arguments':'{}'}}),
    _chunk({'index':'0','id':'call_1','function':{'name':'calculator','arguments':'{}'}}),
    _chunk({'index':0,'id':'call_1','function':{'name':'calculator','arguments':'{}'}},choice=1),
    {'choices':[{'index':0,'delta':{'tool_calls':[]}}]},
])
def test_invalid_native_delta_never_creates_authorized_tool_call(item):
    with pytest.raises(NativeToolCallProtocolError):NativeToolCallAccumulator().add(item)


@pytest.mark.parametrize('argument',[
    'null','[]','"not object"','12','false','', '{','{"a":1,"a":2}',
    '{"a":NaN}', '{"a":Infinity}', '{"a": 1e309}',
])
def test_provider_call_missing_or_invalid_arguments_never_accepted(argument):
    a=NativeToolCallAccumulator()
    a.add(_chunk({'index':0,'id':'call_original','function':{'name':'calculator','arguments':argument}}))
    with pytest.raises(NativeToolCallProtocolError):a.finish()


def test_missing_or_duplicate_provider_generated_ids_are_rejected():
    a=NativeToolCallAccumulator()
    a.add(_chunk({'index':0,'function':{'name':'calculator','arguments':'{}'}}))
    with pytest.raises(NativeToolCallProtocolError,match='Missing actual provider-generated tool ID'):
        a.finish()
    b=NativeToolCallAccumulator()
    b.add(_chunk({'index':0,'id':'same','function':{'name':'calculator','arguments':'{}'}},
                 {'index':1,'id':'same','function':{'name':'other','arguments':'{}'}}))
    with pytest.raises(NativeToolCallProtocolError,match='Duplicate provider'):
        b.finish()


def test_noncontiguous_indices_and_conflicting_names_or_ids_are_rejected():
    a=NativeToolCallAccumulator()
    a.add(_chunk({'index':1,'id':'real','function':{'name':'calculator','arguments':'{}'}}))
    with pytest.raises(NativeToolCallProtocolError,match='Noncontiguous'):
        a.finish()
    b=NativeToolCallAccumulator()
    b.add(_chunk({'index':0,'id':'real1','function':{'name':'calculator','arguments':'{}'}}))
    with pytest.raises(NativeToolCallProtocolError,match='Conflicting provider-generated'):
        b.add(_chunk({'index':0,'id':'real2','function':{}}))
    c=NativeToolCallAccumulator()
    c.add(_chunk({'index':0,'id':'real','function':{'name':'calculator','arguments':'{}'}}))
    with pytest.raises(NativeToolCallProtocolError,match='Conflicting provider function name'):
        c.add(_chunk({'index':0,'function':{'name':'another'}}))


def test_default_text_stream_multi_choice_does_not_trigger_unrequested_native_parser():
    stream=NativeToolCallAccumulator()
    stream.add({'choices':[
        {'index':0,'delta':{'content':'normal JSON text'},'finish_reason':None},
        {'index':1,'delta':{'content':'another textual completion'},'finish_reason':None},
    ]})
    stream.add({'choices':[{'index':1,'delta':{'content':'existing alternative text'}}]})
    assert stream.saw_any is False
    assert stream.finish()==()


def test_very_large_integer_is_rejected_as_native_protocol_error_not_unhandled_valueerror():
    a=NativeToolCallAccumulator(max_argument_chars=10000)
    a.add(_chunk({'index':0,'id':'call_origin','function':{'name':'calculator',
         'arguments':'{"huge":'+('8'*5000)+'}'}}))
    with pytest.raises(NativeToolCallProtocolError):a.finish()


def test_bounded_native_chunks_and_arguments_and_empty_finish():
    a=NativeToolCallAccumulator(max_calls=2,max_argument_chars=8,max_chunks=2)
    a.add(_chunk({'index':0,'id':'real','function':{'name':'x','arguments':'{}'}}))
    a.add(_chunk({'index':0,'function':{'arguments':'  '}}))
    with pytest.raises(NativeToolCallProtocolError,match='Too many streamed'):
        a.add(_chunk({'index':0,'function':{'arguments':'  '}}))
    b=NativeToolCallAccumulator(max_argument_chars=8)
    with pytest.raises(NativeToolCallProtocolError,match='exceeds limit'):
        b.add(_chunk({'index':0,'id':'real','function':{'name':'x','arguments':'{"a":"1234567890"}'}}))
    assert NativeToolCallAccumulator().finish()==()
