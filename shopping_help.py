"""Connect a shopper's message to an order or an existing support request."""

import re

from ticket_inbox import analyse
from workflow import normalize

ORDER_ID = re.compile(r"\bSD[\s-]*(\d+)\b", re.I)
REQUEST_ID = re.compile(r"\bT[\s-]*(\d+)\b", re.I)

REFUND_WORDS = r"\b(refunds?|returns?|reimbursement)\b"
STATUS_WORDS = (r"\b(status|update|news|progress|waiting|yet|pending|happened|requested|submitted|"
                r"approved|processed|issued|track|tracking)\b|"
                r"\b(where(?:'s| is)|when (will|can|should)|how long|check (on|my)|follow[ -]?up|"
                r"have you received|haven't received|never received|still haven't)\b")
NEW_RETURN = r"\b(can i return|want to return|like to return|need a refund|want a refund|like a refund)\b"
DUPLICATE_CHARGE = (r"\b(double|duplicate|second|two)[ -]*(charges?|charged|payments?|billed)\b|"
                    r"\b(charged|billed|debited|paid)\s+(me\s+)?(twice|two times)\b|"
                    r"\b(charge|payment|transaction)\s+(appears|shows up|went through|was taken)\s+twice\b|"
                    r"\bpaid for (the same|one) [^.!?]{1,35} twice\b")
SEND_BACK = r"\b(return|send|ship)\b[^.!?]{0,35}\bback\b|\b(return|send back)\s+(my|the|this|these|it|them)\b"
DELIVERY_WORDS = r"\b(where|track|tracking|arrive|arriving|arrival|delivered|delivery|shipped|shipping|dispatch|eta)\b"


def matching_orders(question, orders):
    """An explicit order number takes precedence over words from item names."""
    numbers = ORDER_ID.findall(question)
    if numbers:
        return list(dict.fromkeys("SD-" + number for number in numbers))
    words = {word.rstrip("s") for word in normalize(question).split() if len(word) >= 3}
    return [code for code, item in orders["item"].items()
            if any(word.rstrip("s") in words for word in normalize(item).split() if len(word) >= 3)]


def next_step(question, model, orders):
    """The classifier covers general topics. A few concrete phrases select a finer action."""
    text = question.lower().replace("’", "'")
    team, reason = analyse(model, [question])[0]
    refund = re.search(REFUND_WORDS, text)
    status = re.search(STATUS_WORDS, text)
    checking_refund = refund and status and not re.search(NEW_RETURN, text)
    duplicate = re.search(DUPLICATE_CHARGE, text)
    returning = re.search(SEND_BACK, text)
    if duplicate and (refund or returning):
        return "Clarify"
    if reason.startswith("Possible separate issues"):
        return "Clarify"
    if checking_refund:
        return "Refund status"
    if duplicate:
        return "Duplicate charge"
    if returning or (refund and re.search(NEW_RETURN, text)):
        return "Refund requests"
    if orders and re.search(DELIVERY_WORDS, text) and team in ("", "Order tracking"):
        return "Order tracking"
    return team or "Clarify"


def refund_matches(question, orders, requests):
    ticket = REQUEST_ID.search(question)
    ticket_id = "T-" + ticket.group(1).zfill(3) if ticket else None
    return [key for key in reversed(requests)
            if requests[key]["team"] == "Refund requests"
            and (not ticket_id or key == ticket_id)
            and (not orders or requests[key]["order_id"] in orders)]
