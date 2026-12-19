"""Conservative text evidence for quarterly earnings releases. No price inputs."""

import re
from datetime import datetime, timedelta

from dateutil.parser import parse

from .filings import ET

_MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?"
)
_DAY = r"\d{1,2}(?:st|nd|rd|th)?"
DATE = re.compile(
    rf"\b(?:{_MONTH}\s+{_DAY}|{_DAY}\s+{_MONTH})\s*,?\s+20\d\d\b", re.IGNORECASE
)
RESULT = re.compile(
    r"\b(?:announc(?:es?|ed|ing)|releas(?:es?|ed|ing)|report(?:s|ed|ing)|publishe[ds]|disclose[ds])\b"
    r".{0,135}?\b(?:results|earnings|financial performance|net (?:sales|income)|revenues?)\b"
    r"|(?:first|second|third|fourth) quarter 20\d\d letter to shareholders"
    r"|issued (?:its )?quarterly financial results|letter to shareholders.{0,90}financial highlights"
    r"|(?:press release|shareholder letter|letter to shareholders).{0,110}?(?:financial results|results for)"
    r"|\b(?:first|second|third|fourth|[1-4](?:st|nd|rd|th))[- ]quarter(?:\s+(?:and full year|fiscal|FY|20\d{2})){0,3}\s+(?:financial )?results"
    r"|\b(?:q[1-4]|[1-4]q|h[12])\s*(?:fy)?\s*20\d\d (?:financial )?results",
    re.IGNORECASE,
)
PERIOD = re.compile(
    r"\b(?:three and (?:six|nine|twelve) months|(?:12|13|16|52|53) (?:and \d{2} )?weeks ended|quarter(?:ly)?|q[1-4]|[1-4]q|h[12]|full[- ]year|fiscal year|(?:three|six|twelve) months|year ended)\b",
    re.IGNORECASE,
)
NONFINAL = re.compile(
    r"\b(?:preliminary|prelim\.|provisional|estimated)\b.{0,60}(?:results|revenues?|sales|financial information)"
    r"|\b(?:production(?: and |, | & )deliver(?:y|ies)|delivery totals)\b"
    r"|(?:narrows|updates|reaffirms|reiterates|raises|lowers).{0,55}(?:outlook|guidance)",
    re.IGNORECASE,
)
NOTICE = re.compile(
    r"\b(?:set to report|will (?:announce|release|publish|report|post)|to (?:announce|publish|release|report) "
    r"(?:its |the )?(?:first|second|third|fourth|q[1-4]|financial)|sets (?:the )?date for|"
    r"announces (?:the )?(?:date|timing) (?:of|for))\b",
    re.IGNORECASE,
)
ITEM = re.compile(r"\bItem\s*2\s*\.\s*02\b", re.IGNORECASE)
NEXT = re.compile(r"\bItem\s*[1-9]\s*\.\s*\d{2}\b|\bSIGNATURES?\b", re.IGNORECASE)
UPDATE = re.compile(
    r"(?:guidance|revenue outlook|expected revenue|production and delivery|preliminary)",
    re.IGNORECASE,
)


def sections(doc):
    text = " ".join(doc["text"].split())
    if doc["kind"].startswith("8-K"):
        for anchor in ITEM.finditer(text):
            start = anchor.end()
            end = NEXT.search(text, start)
            yield "item", text[start : end.start() if end else None]
    elif doc["kind"].startswith("6-K"):
        # Remove cover-page and signature dates, which need not be the dateline.
        body = re.split(r"(?i)\b(?:Form 40-F|Form 40F)\b", text, maxsplit=1)[-1]
        yield "body", re.split(r"(?i)\bSIGNATURES?\b", body, maxsplit=1)[0]
    else:
        yield "exhibit", text


ADMIN = re.compile(
    r"annual general meeting results|results of (?:(?:the|its|20\d\d) )?(?:voting|annual general meeting)|notice of (?:the )?annual general meeting"
    r"|files? (?:its )?(?:annual|integrated) report|annual report (?:on|and) form 20-f"
    r"|results of (?:a |the )?(?:clinical|phase [1-3i])|poll results|notice of board meeting"
    r"|date of board meeting|announcement of board meeting|results.{0,100}subsidiary|subsidiary.{0,80}results",
    re.IGNORECASE,
)


def dateline(section, text, accepted):
    for m in DATE.finditer(text[:2400]):
        prefix = text[max(0, m.start() - 95) : m.start()]
        if re.search(
            r"(?:ended|ending|as of|through|period of report|date of report|signed|signature|"
            r"effective|year ending|quarter ending)\W*$",
            prefix,
            re.IGNORECASE,
        ):
            continue
        try:
            day = parse(m.group()).date()
        except ValueError:
            continue
        if not accepted - timedelta(days=10) <= day <= accepted:
            continue
        if section == "item":
            if not re.search(r"(?:\bo\s*n|\bdated|\bof)\s*$", prefix, re.IGNORECASE):
                continue
            if not re.search(
                r"announc|issu|releas|report|furnish|publish|post|ma[dk]e|disclos",
                text[m.end() : m.end() + 290],
                re.IGNORECASE,
            ):
                continue
        elif re.search(
            r"(?:call|webcast|conference|presentation|meeting).{0,50}$",
            prefix,
            re.IGNORECASE,
        ):
            continue
        return day


def classify(documents, available, form, *, tagged=True):
    """A decision is specific to one accession. Ambiguity never implies a release."""
    day = datetime.fromisoformat(available).astimezone(ET).date()
    if (
        form.startswith("8-K")
        and not tagged
        and not any(
            ITEM.search(d["text"]) for d in documents if d["kind"].startswith("8-K")
        )
    ):
        return {"status": "other", "reason": "no Item 2.02 in fallback filing"}
    if form.endswith("/A"):
        return {"status": "review", "reason": "amendment"}
    hits = []
    uncertain = False
    update = False
    for doc in documents:
        for kind, txt in sections(doc):
            lead = txt[:2400]
            if not lead or (
                form.startswith("6-K")
                and (
                    ADMIN.search(lead)
                    or re.search(
                        r"management.s discussion and analysis|dividend payment timetable",
                        lead,
                        re.IGNORECASE,
                    )
                )
            ):
                continue
            if re.search(
                r"preliminary (?:unaudited )?(?:financial )?results|results of (?:the )?(?:audit|internal) (?:committee|investigation)",
                lead[:570],
                re.IGNORECASE,
            ):
                update = True
                continue
            result = RESULT.search(lead)
            flags = [NONFINAL.search(lead[:800]), NOTICE.search(lead[:800])]
            if result and re.search(
                r"guidance|outlook|preliminary|reaffirm|reiterat|expects?\b|projected|estimated|will report",
                result.group(),
                re.IGNORECASE,
            ):
                update = True
                continue
            if any(
                flag and (not result or flag.start() <= result.end()) for flag in flags
            ):
                update = True
                continue
            if not result or not PERIOD.search(lead):
                if UPDATE.search(lead[:450]):
                    update = True
                elif re.search(
                    r"financial results|earnings release|quarterly results|results for the",
                    lead,
                    re.IGNORECASE,
                ):
                    uncertain = True
                continue
            context = lead[max(0, result.start() - 100) : result.end() + 180]
            if form.startswith("6-K") and (
                not PERIOD.search(context)
                or re.search(
                    r"are results extracted|reported.?.? are|will be held|voting|annual general meeting|based on results|annual report",
                    context,
                    re.IGNORECASE,
                )
            ):
                uncertain = True
                continue
            date = dateline(kind, lead, day)
            if not date:
                uncertain = True
                continue
            evidence = lead[max(0, result.start() - 165) : result.end() + 315]
            hits.append((date, kind, doc["name"], evidence))
    if len({h[0] for h in hits}) > 1:
        return {
            "status": "review",
            "reason": "conflicting dates",
            "evidence": str(sorted({str(r[0]) for r in hits})),
        }
    if hits:
        date, kind, filename, text = hits[0]
        return {
            "status": "release",
            "reason": kind,
            "day": date.isoformat(),
            "document": filename,
            "evidence": text,
        }
    if update and not uncertain:
        return {"status": "other", "reason": "preliminary, guidance or notice"}
    if uncertain or form.startswith("8-K"):
        return {"status": "review", "reason": "insufficient results evidence"}
    return {"status": "other", "reason": "no identified results content"}
