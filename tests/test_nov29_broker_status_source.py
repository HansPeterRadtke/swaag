"""The separately selected Raspi broker read never means permission fallback."""
from __future__ import annotations

import json
import subprocess
import time

import pytest

from scripts.demos.nov28_core_agent_oneuse import broker_admitted, BROKER_OWNER


def test_explicit_raspi_ssh_uses_only_fixed_authenticated_read_and_real_active_lease(monkeypatch):
    lease='rb_synthetic_transport_test'
    calls=[]
    def read(command, **kwargs):
        calls.append((command, kwargs))
        return json.dumps({'machines': {'thor': {'requests': [
            {'request_id': lease, 'owner': BROKER_OWNER, 'state':'active',
             'expires_at': time.time()+600}]}}})
    monkeypatch.setenv('SWAAG_CORE_BROKER_STATUS_SOURCE','raspi-ssh')
    monkeypatch.setattr(subprocess,'check_output',read)
    result=broker_admitted(lease)
    assert result['lease_id']==lease and result['state']=='active'
    assert len(calls)==1
    assert calls[0][0]==['ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',
                        '-o','ConnectTimeout=6','raspi','/data/bin/resource-broker','status']
    assert calls[0][1]['timeout']==30


def test_broker_status_source_unknown_or_ssh_denied_never_falls_back(monkeypatch):
    monkeypatch.setenv('SWAAG_CORE_BROKER_STATUS_SOURCE','unknown')
    def forbidden(*args, **kwargs):
        raise AssertionError('No broker read permitted for unknown source')
    monkeypatch.setattr(subprocess,'check_output',forbidden)
    with pytest.raises(ValueError,match='Unknown broker status source'):
        broker_admitted('rb_synthetic_transport_test')
    monkeypatch.setenv('SWAAG_CORE_BROKER_STATUS_SOURCE','raspi-ssh')
    def denied(command, **kwargs):
        assert command[0]=='ssh'
        raise subprocess.CalledProcessError(255, command)
    monkeypatch.setattr(subprocess,'check_output',denied)
    with pytest.raises(subprocess.CalledProcessError):
        broker_admitted('rb_synthetic_transport_test')


def test_raspi_ssh_can_never_authorize_a_denied_or_stale_lease(monkeypatch):
    monkeypatch.setenv('SWAAG_CORE_BROKER_STATUS_SOURCE','raspi-ssh')
    lease='rb_synthetic_transport_test'
    def read(command, **kwargs):
        return json.dumps({'machines': {'thor': {'requests': [
            {'request_id': lease, 'owner': BROKER_OWNER, 'state':'denied',
             'expires_at': time.time()+600}]}}})
    monkeypatch.setattr(subprocess,'check_output',read)
    with pytest.raises(ValueError,match='not active'):
        broker_admitted(lease)
    def stale(command, **kwargs):
        return json.dumps({'machines': {'thor': {'requests': [
            {'request_id': lease, 'owner': BROKER_OWNER, 'state':'active',
             'expires_at': time.time()-10}]}}})
    monkeypatch.setattr(subprocess,'check_output',stale)
    with pytest.raises(ValueError,match='expired'):
        broker_admitted(lease)
