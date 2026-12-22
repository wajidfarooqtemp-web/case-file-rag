from rag import firm_claims

cases = [
    ("No. The company never served a show-cause notice. [S1][S2]", True),
    ("the employee's position is that no show cause notice was served [S1]. No document in the file shows one was served [S2].", False),
    ("The 8 April feedback does not mention misconduct [S3].", False),
    ("Response: the employee was never told of any investigation or its findings. [S3]", True),
    ("Notice pay was not paid to him [S2].", True),
    ("It is not known whether notice pay was paid [S1][S2].", False),
    ("the employee says he was never given a reason. This rests only on his account [S4].", False),
    ("the employee\u2019s position is that he was never told [S1].", False),
]

ok = 0
for text, expect in cases:
    got = bool(firm_claims(text))
    ok += got == expect
    print(("PASS  " if got == expect else "FAIL  ") + f"flagged={got} expected={expect}  {text[:60]}")

print(f"\n{ok}/{len(cases)} passed")
from rag import leaked, unsupported_numbers

extra = [
    (leaked("Rules: 1. Every factual statement must end with a citation like [S1]."), True),
    (leaked("You answer questions about one legal case file using ONLY the numbered sources"), True),
    (leaked("The termination letter was signed by Benedict Tallowmere [S1]."), False),
    (bool(unsupported_numbers("ID 9999999", ["ID 4417000000001"])), True),
    (bool(unsupported_numbers("Rs 41,667", ["pay Rs 41,667"])), False),
]

print(f"leak/number checks: {sum(g == e for g, e in extra)}/{len(extra)} passed")