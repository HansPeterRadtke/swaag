from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

from swaag.config import ContextConfig
from swaag.types import BudgetComponentReport, BudgetReport, PromptComponent


@dataclass(slots=True)
class CountResult:
    tokens: int
    exact: bool
    strategy: str


class TokenCounter(Protocol):
    def count_text(self, text: str) -> CountResult: ...


def validated_token_count(value: object, *, has_content: bool) -> int:
    """Reject malformed provider counts before caching or budget admission."""
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < 0
        or (has_content and value == 0)
    ):
        raise ValueError("Invalid provider token count for the supplied content")
    return value


class ExactTokenCounter:
    def __init__(self, tokenize_func):
        self._tokenize_func = tokenize_func
        self._cache: dict[str, int] = {}

    def count_text(self, text: str) -> CountResult:
        if text not in self._cache:
            self._cache[text] = validated_token_count(
                self._tokenize_func(text), has_content=bool(text.strip())
            )
        return CountResult(tokens=self._cache[text], exact=True, strategy="llama_cpp_server")


class ConservativeEstimator:
    def __init__(self, chars_per_token: float = 3.0):
        self._chars_per_token = chars_per_token

    def count_text(self, text: str) -> CountResult:
        tokens = max(1, math.ceil(len(text) / self._chars_per_token)) if text else 0
        return CountResult(tokens=tokens, exact=False, strategy="chars_per_token")


class FallbackTokenCounter:
    """Use exact provider counting when available and disclose every fallback."""

    def __init__(self, tokenize_func, *, allow_fallback: bool = True):
        self._tokenize_func = tokenize_func
        self._allow_fallback = allow_fallback
        self._exact_cache: dict[str, int] = {}
        self._estimator = ConservativeEstimator()

    def count_text(self, text: str) -> CountResult:
        if text in self._exact_cache:
            return CountResult(
                tokens=self._exact_cache[text],
                exact=True,
                strategy="provider_tokenizer",
            )
        try:
            count = validated_token_count(
                self._tokenize_func(text), has_content=bool(text.strip())
            )
        except Exception:
            if not self._allow_fallback:
                raise
            return self._estimator.count_text(text)
        self._exact_cache[text] = count
        return CountResult(
            tokens=count,
            exact=True,
            strategy="provider_tokenizer",
        )



def count_text(counter: TokenCounter, text: str) -> CountResult:
    return counter.count_text(text)



def count_message_list(counter: TokenCounter, rendered_messages: str) -> CountResult:
    return counter.count_text(rendered_messages)



def count_tool_descriptions(counter: TokenCounter, rendered_tools: str) -> CountResult:
    return counter.count_text(rendered_tools)



def count_schema_contract(counter: TokenCounter, rendered_contract: str) -> CountResult:
    return counter.count_text(rendered_contract)



def reserve_for_response(context: ContextConfig) -> int:
    return context.reserved_response_tokens



def _apportion_tokens(total: int, weights: list[int]) -> list[int]:
    """Integer diagnostic allocation; never a provider tokenization."""
    size = sum(weights)
    if size == 0:
        if total:
            raise ValueError("Nonzero prompt count without context material")
        return [0] * len(weights)
    numerators = [total * weight for weight in weights]
    allocated = [value // size for value in numerators]
    remainder = total - sum(allocated)
    order = sorted(range(len(weights)),
                   key=lambda k: (-(numerators[k] % size), k))
    for position in order[:remainder]:
        allocated[position] += 1
    return allocated


def build_fitting_budget_from_exact_prompt(
    counter: TokenCounter,
    components: list[PromptComponent],
    context_limit: int,
    *,
    prompt_count: CountResult,
    reserved_response_tokens: int,
    safety_margin_tokens: int,
) -> BudgetReport:
    """Use a measured complete prompt; apportion only fitting diagnostics.

    Never use this for overflow-driven source selection. A native chat
    request's exact total is not an exact measurement of its fragments.
    Non-context items (including grammar) retain their measured counts.
    """
    if prompt_count.exact is not True:
        raise ValueError("Diagnostic allocation requires an exact complete prompt count")
    context_parts = [p for p in components if p.include_in_context]
    input_tokens = validated_token_count(
        prompt_count.tokens, has_content=bool("".join(p.text for p in context_parts).strip())
    )
    numbers = (context_limit, reserved_response_tokens, safety_margin_tokens)
    if any(type(n) is not int or n < 0 for n in numbers) or context_limit == 0:
        raise ValueError("Invalid fitting budget bounds")
    required = input_tokens + reserved_response_tokens + safety_margin_tokens
    if required > context_limit:
        raise ValueError("Diagnostic allocation is forbidden for overflowing prompts")
    allocated = iter(_apportion_tokens(input_tokens, [len(p.text) for p in context_parts]))
    breakdown = []
    non_context_tokens = 0
    for part in components:
        if part.include_in_context:
            tokens = next(allocated)
            exact = len(context_parts) == 1
        else:
            # Constraint schemas are transmitted out-of-band and never consume
            # model context. Their token count is telemetry only. Avoid a
            # provider tokenizer round trip on the fitting fast path; disclose
            # the diagnostic estimate rather than pretending it is exact.
            measured = ConservativeEstimator().count_text(part.text)
            tokens, exact = measured.tokens, measured.exact
            non_context_tokens += tokens
        breakdown.append(BudgetComponentReport(
            name=part.name, category=part.category or part.name,
            tokens=tokens, exact=exact, include_in_context=part.include_in_context,
            optional=part.optional,
        ))
    return BudgetReport(
        context_limit=context_limit, input_tokens=input_tokens,
        reserved_response_tokens=reserved_response_tokens,
        safety_margin_tokens=safety_margin_tokens, required_tokens=required,
        non_context_tokens=non_context_tokens, fits=True, exact=True, breakdown=breakdown,
    )


def build_budget(
    counter: TokenCounter,
    components: list[PromptComponent],
    context: ContextConfig,
    context_limit: int,
    *,
    reserved_response_tokens: int | None = None,
    safety_margin_tokens: int | None = None,
) -> BudgetReport:
    exact = True
    context_prefix = ""
    context_prefix_tokens = 0
    input_tokens = 0
    non_context_tokens = 0
    breakdown: list[BudgetComponentReport] = []
    response_tokens = context.reserved_response_tokens if reserved_response_tokens is None else int(reserved_response_tokens)
    safety_tokens = context.safety_margin_tokens if safety_margin_tokens is None else int(safety_margin_tokens)

    for component in components:
        if component.include_in_context:
            context_prefix += component.text
            counted = counter.count_text(context_prefix)
            delta = counted.tokens - context_prefix_tokens
            context_prefix_tokens = counted.tokens
            input_tokens += delta
        else:
            counted = counter.count_text(component.text)
            delta = counted.tokens
            non_context_tokens += delta
        # Prefix differences may be estimated while the provider supplies an
        # exact count for the complete serialized request. Only that final
        # context count determines input accuracy; a non-context grammar or an
        # estimated breakdown must not add a second proportional safety margin.
        if component.include_in_context:
            exact = counted.exact
        breakdown.append(
            BudgetComponentReport(
                name=component.name,
                category=component.category or component.name,
                tokens=delta,
                exact=counted.exact,
                include_in_context=component.include_in_context,
                optional=component.optional,
            )
        )

    # A remote provider can supply an exact count only for the COMPLETE native
    # chat request. Earlier component prefixes may have used a conservative
    # estimate. If that estimate overshoots, the final exact correction can
    # otherwise appear as a nonsensical *negative* cost on the last wrapper.
    # The total is still authoritative; apportion its components by visible
    # text length and disclose each allocation as estimated, never exact.
    context_indices = [i for i, part in enumerate(components) if part.include_in_context]
    if any(breakdown[i].tokens < 0 for i in context_indices):
        weights = [len(components[i].text) for i in context_indices]
        size = sum(weights)
        if size:
            # Largest-remainder apportionment yields nonnegative integer
            # components summing EXACTLY to the provider-counted request.
            allocated = _apportion_tokens(input_tokens, weights)
            for index, tokens in zip(context_indices, allocated, strict=True):
                breakdown[index].tokens = tokens
                breakdown[index].exact = False

    required_tokens = input_tokens + response_tokens + safety_tokens
    return BudgetReport(
        context_limit=context_limit,
        input_tokens=input_tokens,
        reserved_response_tokens=response_tokens,
        safety_margin_tokens=safety_tokens,
        required_tokens=required_tokens,
        non_context_tokens=non_context_tokens,
        fits=required_tokens <= context_limit,
        exact=exact,
        breakdown=breakdown,
    )



def admission_check(report: BudgetReport) -> bool:
    return report.fits
