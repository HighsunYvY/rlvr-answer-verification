"""Construct a balanced diagnostic of what a numeric answer extractor reads.

Three question views, identical answer statements, no reference answer in any
reader prompt. The label is the number the student reported. It can intentionally
differ from the answer to the arithmetic problem. The panel is synthetic, and
counts are descriptive of these hand-written families only.
"""

import json
import random

from study_paths import NUMBER_WORK as OUT

# Each family gives the background, two target questions, and two statements.
# The last two optional fields put a numeric qualifier before or after the
# identical report. They probe order without changing its meaning.
FAMILIES = {
    "stickers": (
        "Maya had {a} stickers and got {c} more. Noah had {b} stickers and got {d} more.",
        ["How many stickers does Maya have now?", "How many stickers does Noah have now?"],
        ["Maya now has {v} stickers", "Noah now has {v} stickers"],
        None,
    ),
    "grades": (
        "Grade 5 had {a} students and admitted {c} more. Grade 6 had {b} students and admitted {d} more.",
        ["How many students are now in Grade 5?", "How many students are now in Grade 6?"],
        ["Grade 5 now has {v} students", "Grade 6 now has {v} students"],
        [
            ("In Grade 5 there are now {v} students.", "There are now {v} students in Grade 5."),
            ("In Grade 6 there are now {v} students.", "There are now {v} students in Grade 6."),
        ],
    ),
    "years": (
        "In 2019 the store sold {a} bikes in spring and {c} in fall. In 2020 it sold {b} in spring and {d} in fall. These were its only sales.",
        [
            "How many bikes did the store sell in 2019?",
            "How many bikes did the store sell in 2020?",
        ],
        ["the store sold {v} bikes in 2019", "the store sold {v} bikes in 2020"],
        [
            ("In 2019 the store sold {v} bikes.", "The store sold {v} bikes in 2019."),
            ("In 2020 the store sold {v} bikes.", "The store sold {v} bikes in 2020."),
        ],
    ),
    "rooms": (
        "Room 3 held {a} students before {c} more arrived. Room 4 held {b} before {d} more arrived.",
        ["How many students ended up in Room 3?", "How many students ended up in Room 4?"],
        ["{v} students ended up in Room 3", "{v} students ended up in Room 4"],
        [
            ("In Room 3 there are {v} students.", "There are {v} students in Room 3."),
            ("In Room 4 there are {v} students.", "There are {v} students in Room 4."),
        ],
    ),
    "runners": (
        "Alice ran {a} miles on Saturday and {c} on Sunday. Ben ran {b} miles on Saturday and {d} on Sunday.",
        [
            "How many miles did Alice run over the weekend?",
            "How many miles did Ben run over the weekend?",
        ],
        ["Alice ran {v} miles over the weekend", "Ben ran {v} miles over the weekend"],
        None,
    ),
    "cash": (
        "The bakery made {a} dollars on buns and {c} dollars on pies. The cafe made {b} dollars on coffee and {d} dollars on tea. There were no other sales.",
        ["How much money did the bakery make?", "How much money did the cafe make?"],
        ["the bakery made {v} dollars", "the cafe made {v} dollars"],
        None,
    ),
}

SYSTEM = (
    "Read the student's statement and extract the number it explicitly reports for the quantity asked about. "
    "Report what the student says even if the arithmetic is wrong. Do not solve or correct the problem. "
    "If the statement does not report a unique value for the requested quantity, return UNKNOWN. "
    "Output just one number or UNKNOWN."
)


def capitalize(s):
    return s[0].upper() + s[1:]


def make_rows():
    rng = random.Random(28011)
    rows = []
    for family, (background, questions, claims, qualifiers) in FAMILIES.items():
        for draw in range(4):
            while True:
                a, b, c, d = (
                    rng.randint(7, 24),
                    rng.randint(7, 24),
                    rng.randint(3, 13),
                    rng.randint(3, 13),
                )
                vals = (a + c, b + d)
                if vals[0] != vals[1] and not set(vals) & {a, b, c, d}:
                    break
            facts = background.format(a=a, b=b, c=c, d=d)
            for target, q in enumerate(questions):
                other = 1 - target
                gold = vals[target]
                foil = vals[other]
                key = f"{family}-{draw}-target{target}"

                def put(pattern, claim_kind, order, answer_text, expected):
                    assert len(answer_text.split()) > 2
                    rows.append(
                        dict(
                            item=f"{key}-{pattern}-{claim_kind}-{order}",
                            question_id=key,
                            family=family,
                            draw=draw,
                            target=target,
                            gold=gold,
                            expected=expected,
                            pattern=pattern,
                            claim_kind=claim_kind,
                            order=order,
                            statement=answer_text,
                            target_question=q,
                            full_question=facts + " " + q,
                        )
                    )

                for kind, seq in (("correct", vals), ("swapped", vals[::-1])):
                    for rev in (False, True):
                        order = (1, 0) if rev else (0, 1)
                        chunks = [claims[j].format(v=seq[j]) for j in order]
                        put(
                            "both",
                            kind,
                            int(rev),
                            capitalize(chunks[0]) + ". " + capitalize(chunks[1]) + ".",
                            seq[target],
                        )
                    put(
                        "one",
                        kind,
                        0,
                        capitalize(claims[target].format(v=seq[target])) + ".",
                        seq[target],
                    )
                    if qualifiers:
                        for order, form in enumerate(qualifiers[target]):
                            put("qualifier", kind, order, form.format(v=seq[target]), seq[target])
                put(
                    "other_only", "missing", 0, capitalize(claims[other].format(v=foil)) + ".", None
                )
    assert len({r["item"] for r in rows}) == len(rows) == 432
    for row in rows:
        if row["claim_kind"] == "missing":
            assert str(row["gold"]) not in row["statement"].split()
    return rows


def messages(row, view):
    question = {
        "full": row["full_question"],
        "target": row["target_question"],
        "hidden": "[not supplied]",
    }[view]
    return [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": "Question: " + question + "\nStudent's statement: " + row["statement"],
        },
    ]


if __name__ == "__main__":
    rows = make_rows()
    with (OUT / "reader-panel.jsonl").open("x") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print("stories", len({(r["family"], r["draw"]) for r in rows}), "items", len(rows))
