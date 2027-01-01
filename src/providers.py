import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Callable, Optional

from openai import OpenAI
from groq import Groq
from google import genai

from src import config


class ProviderError(Exception):
    """General LLM provider failure."""


class RateLimitError(ProviderError):
    """Provider rate limit remained after retries."""


def _is_rate_limit_error(error: Exception) -> bool:
    """Identify HTTP 429 responses from provider SDK exceptions."""
    status_code = getattr(error, "status_code", None)

    if status_code is None:
        response = getattr(error, "response", None)
        status_code = getattr(response, "status_code", None)

    return status_code == 429


def _get_retry_after(error: Exception) -> Optional[float]:
    """Read Retry-After as seconds or an HTTP date."""

    response = getattr(error, "response", None)
    headers = getattr(response, "headers", {}) or {}

    retry_after = headers.get("Retry-After")
    if retry_after is None:
        retry_after = headers.get("retry-after")

    if retry_after is None:
        return None

    try:
        return max(0.0, float(retry_after))
    except (TypeError, ValueError):
        pass

    try:
        retry_date = parsedate_to_datetime(retry_after)

        if retry_date.tzinfo is None:
            retry_date = retry_date.replace(tzinfo=timezone.utc)

        delay = (
            retry_date - datetime.now(timezone.utc)
        ).total_seconds()

        return max(0.0, delay)

    except (TypeError, ValueError, OverflowError):
        return None


def call_with_rate_limit_retry(
    operation: Callable[[], str],
) -> str:
    """
    Retry HTTP 429 errors using Retry-After or exponential backoff.
    The configured retry count does not include the first attempt.
    """

    max_retries = config.MAX_RATE_LIMIT_RETRIES
    base_delay = config.RATE_LIMIT_BASE_DELAY

    for attempt in range(max_retries + 1):
        try:
            return operation()

        except Exception as error:
            if not _is_rate_limit_error(error):
                raise ProviderError(
                    f"Provider request failed: {error}"
                ) from error

            if attempt >= max_retries:
                raise RateLimitError(
                    f"Rate limit persisted after {max_retries} retries"
                ) from error

            retry_after = _get_retry_after(error)

            if retry_after is not None:
                delay = retry_after
            else:
                delay = base_delay * (2 ** attempt)

            # Prevent an unexpectedly long wait.
            delay = min(delay, 8.0)

            time.sleep(delay)

    raise ProviderError("Provider request could not be completed")


def call_openai(prompt: str) -> str:
    if not config.OPENAI_API_KEY:
        raise ProviderError("OpenAI API key is not configured")

    try:
        client = OpenAI(
            api_key=config.OPENAI_API_KEY,
            timeout=config.REQUEST_TIMEOUT,
            max_retries=0,
        )

        response = call_with_rate_limit_retry(
            lambda: client.chat.completions.create(
                model=config.OPENAI_MODEL,
                messages=[{"role": "user", "content": prompt}],
            )
        )

        return response.choices[0].message.content or ""

    except ProviderError:
        raise
    except Exception as error:
        raise ProviderError(f"OpenAI failed: {error}") from error


def call_groq(prompt: str) -> str:
    if not config.GROQ_API_KEY:
        raise ProviderError("Groq API key is not configured")

    try:
        client = Groq(
            api_key=config.GROQ_API_KEY,
            timeout=config.REQUEST_TIMEOUT,
            max_retries=0,
        )

        response = call_with_rate_limit_retry(
            lambda: client.chat.completions.create(
                model=config.GROQ_MODEL,
                messages=[{"role": "user", "content": prompt}],
            )
        )

        return response.choices[0].message.content or ""

    except ProviderError:
        raise
    except Exception as error:
        raise ProviderError(f"Groq failed: {error}") from error


def call_gemini(prompt: str) -> str:
    if not config.GEMINI_API_KEY:
        raise ProviderError("Gemini API key is not configured")

    try:
        client = genai.Client(api_key=config.GEMINI_API_KEY)

        response = call_with_rate_limit_retry(
            lambda: client.models.generate_content(
                model=config.GEMINI_MODEL,
                contents=prompt,
            )
        )

        if not response.text:
            raise ProviderError("Gemini returned an empty response")

        return response.text

    except ProviderError:
        raise
    except Exception as error:
        raise ProviderError(f"Gemini failed: {error}") from error


PROVIDERS: dict[str, Callable[[str], str]] = {
    "openai": call_openai,
    "groq": call_groq,
    "gemini": call_gemini,
}


def generate_with_failover(
    prompt: str,
    primary: Optional[Callable[[str], str]] = None,
    secondary: Optional[Callable[[str], str]] = None,
) -> dict:
    """Try the primary provider, then fail over to the secondary."""

    primary_name = config.PRIMARY_PROVIDER.lower()
    secondary_name = config.SECONDARY_PROVIDER.lower()

    primary_call = primary or PROVIDERS.get(primary_name)
    secondary_call = secondary or PROVIDERS.get(secondary_name)

    if primary_call is None:
        raise ProviderError(
            f"Unknown primary provider: {primary_name}"
        )

    if secondary_call is None:
        raise ProviderError(
            f"Unknown secondary provider: {secondary_name}"
        )

    try:
        result = primary_call(prompt)

        return {
            "success": True,
            "provider": primary_name,
            "response": result,
            "failed_over": False,
        }

    except Exception as primary_error:
        try:
            result = secondary_call(prompt)

            return {
                "success": True,
                "provider": secondary_name,
                "response": result,
                "failed_over": True,
            }

        except Exception as secondary_error:
            raise ProviderError(
                "Both providers failed. "
                f"Primary: {primary_error}. "
                f"Secondary: {secondary_error}"
            ) from secondary_error