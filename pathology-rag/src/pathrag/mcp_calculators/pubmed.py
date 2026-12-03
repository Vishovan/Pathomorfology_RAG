"""Адаптация фильтров к опубликованной схеме PubMed MCP."""
from ..retrieval.pubmed_query import parse_pubmed_query, pubmed_date_range, pubmed_search_term


def pubmed_arguments(schema, args, date_from=None, date_to=None, publication_type=None):
    properties = schema.get("properties", {})
    query = args.get("query") or ""
    subject, start, end, kind = parse_pubmed_query(query)
    start, end, kind = date_from or start, date_to or end, publication_type or kind
    native_dates = "dateRange" in properties
    native_types = "publicationTypes" in properties
    payload = dict(args)
    if native_dates and (start or end):
        minimum, maximum = pubmed_date_range(start, end)
        payload["dateRange"] = {"minDate": minimum, "maxDate": maximum, "dateType": "pdat"}
    if native_types and kind:
        payload["publicationTypes"] = [kind]
    if subject or (not native_dates and (start or end)) or (not native_types and kind):
        payload["query"] = pubmed_search_term(
            subject, date_from=start if not native_dates else None,
            date_to=end if not native_dates else None, publication_type=kind if not native_types else None,
        )
    elif "query" not in schema.get("required", []):
        payload.pop("query", None)
    return payload
