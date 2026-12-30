from dataclasses import asdict

import pytest

from swaag.runtime import AgentRuntime
from swaag.types import Message


@pytest.mark.parametrize('builder', ['standard', 'lean', 'capability', 'terminal'])
def test_question_resolution_can_cite_visible_user_message_sources(make_config, builder):
    runtime = AgentRuntime(make_config(), model_client=object())
    state = runtime.create_or_load_session()
    references = []
    for text in ['Wait for approval.', 'I approve the local publication.']:
        event = runtime.history.record_event(state, 'message_added', {
            'message': asdict(Message(role='user', content=text, created_at='now')),
        })
        references.append(event.sequence)
    messages = runtime.history.read_authoritative_messages(state.session_id)
    kwargs = dict(original_request='Wait for approval.', pending_user_messages=[])
    if builder in {'standard', 'lean'}:
        assembly = runtime.prompts.build_agent_action_prompt(messages, [], prompt_mode=builder, **kwargs)
    elif builder == 'capability':
        assembly = runtime.prompts.build_agent_capability_selection_prompt(messages, capability_index=[], **kwargs)
    else:
        assembly = runtime.prompts.build_agent_terminal_response_prompt(messages, **kwargs)
    # Capability selection deliberately receives only the current user turn.
    # The full action and terminal contracts retain older cited user evidence.
    expected_references = references[-1:] if builder == 'capability' else references
    for sequence in expected_references:
        assert f'[USER MESSAGE SOURCE sequence={sequence}]' in assembly.prompt_text
    assert 'I approve the local publication.' in assembly.prompt_text
    assert 'Wait for approval.' in assembly.prompt_text
    if builder == 'capability':
        assert f'[USER MESSAGE SOURCE sequence={references[0]}]' not in assembly.prompt_text


@pytest.mark.parametrize('role, metadata', [
    ('user', {}),
    ('user', {'source_message_event_sequence': True}),
    ('tool', {'source_message_event_sequence': 153}),
])
def test_user_citation_is_not_invented_or_assigned_to_tool_output(make_config, role, metadata):
    runtime = AgentRuntime(make_config(), model_client=object())
    message = Message(role=role, content='Quoted approval.', created_at='now', metadata=metadata)
    assert runtime.prompts.user_message_provenance(message) == ''


def test_capability_selection_guides_workspace_files_away_from_attachment_and_artifact_readers(make_config):
    runtime = AgentRuntime(make_config(), model_client=object())
    state = runtime.create_or_load_session()
    assembly = runtime.prompts.build_agent_capability_selection_prompt(
        messages=runtime.history.read_authoritative_messages(state.session_id),
        original_request='Read README.md and calculate 17 + 25.',
        pending_user_messages=[],
        capability_index=[
            ('read_attachment', 'Read an uploaded attachment.', ''),
            ('read_artifact', 'Read a persisted tool-output artifact.', ''),
            ('read_file', 'Read an actual file from the current workspace.', ''),
            ('read_text', 'Read text or notes.', ''),
            ('calculator', 'Evaluate safe arithmetic and rounding.', ''),
        ],
    )
    prompt = assembly.prompt_text
    assert 'names a file path in the current workspace' in prompt
    assert 'prefer read_file' in prompt
    assert 'do not choose read_attachment or read_artifact' in prompt
    assert 'calculator together with the source-reading capability' in prompt
    assert 'already loaded must not be selected again' in prompt
    assert 'Return an empty capabilities array' in prompt
    assert 'do not choose several capabilities' not in prompt


def test_capability_selection_omits_older_conversation_history():
    from swaag.runtime import AgentRuntime
    from swaag.config import load_config
    from swaag.types import Message
    cfg=load_config()
    rt=AgentRuntime(cfg, model_client=None)
    msgs=[Message(role="user",content="Old unrelated context " + "x"*5000,created_at="t0"), Message(role="user",content="Read colors.txt",created_at="t1")]
    a=rt.prompts.build_agent_capability_selection_prompt(msgs, original_request="Read colors.txt", pending_user_messages=[], capability_index=[("read_file","read file","")])
    assert "Old unrelated context" not in a.prompt_text
    assert "Read colors.txt" in a.prompt_text
