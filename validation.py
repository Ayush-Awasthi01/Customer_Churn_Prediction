"""Request validation at the HTTP boundary. Only these messages are client-visible."""
import json

CSV_BYTES = 1_500_000
AUTH_BYTES = 4096


class InvalidInput(ValueError):
    """A fixed validation message or one containing only a schema field or row number."""


def unique_object(pairs):
    obj = {}
    for name, value in pairs:
        if name in obj:
            raise InvalidInput("Duplicate JSON fields are not supported.")
        obj[name] = value
    return obj


def fields(obj, required, optional=()):
    if not isinstance(obj, dict):
        raise InvalidInput("Expected a JSON object.")
    if not set(required) <= obj.keys() or obj.keys() - set(required) - set(optional):
        raise InvalidInput("Check required fields and remove unexpected fields.")
    return obj


def read_json(limit=None):
    from flask import request
    from werkzeug.exceptions import RequestEntityTooLarge, UnsupportedMediaType

    if not request.is_json:
        raise UnsupportedMediaType()
    if limit:
        request.max_content_length = limit
        if request.content_length and request.content_length > limit:
            raise RequestEntityTooLarge()
    try:
        obj = json.loads(request.get_data(cache=False).decode("utf-8"), object_pairs_hook=unique_object)
    except (UnicodeError, ValueError, RecursionError):
        raise InvalidInput("Use valid UTF-8 JSON with unique field names.") from None
    if not isinstance(obj, dict):
        raise InvalidInput("Expected a JSON object.")
    return obj


def auth_fields(*names):
    return fields(read_json(AUTH_BYTES), names)
