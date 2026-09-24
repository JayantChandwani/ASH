"""Pipeline test for ash.global_alignment: two agents with disjoint
vocabularies, one reality, the full loss set, proper logging.

Checks (all must pass for exit code 0):
  1. cross-agent agreement: low_battery (A) == low_power (B) -> same row
     and drone_frozen (A) == quad_stuck (B) -> same row
  2. relation scorer predicts the pooled facts' relations
  3. diversity: concept rows are not collapsed (max |cos| below 0.9)
  4. balance: reports assignment mass per concept (soft check, logged)
"""
from __future__ import annotations

import logging
import sys

import torch

sys.path.insert(0, "/home/users/Jayant/ASH")

from ash.global_alignment.model import GlobalAligner
from ash.global_alignment.relations import RELATIONS, Relation

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)-7s %(message)s")
log = logging.getLogger("check")


def main() -> int:
    aligner = GlobalAligner(k=6, d=32)
    log.info("aligner initialised: K=6 concepts, d=32")

    anchors = [                                   # (text, concept row)
        ("A low_battery", 0), ("A drone_frozen", 3),
        ("A return_home", 1), ("A miss_targets", 2),
        ("B low_power", 0), ("B quad_stuck", 3),
        ("B go_home", 1), ("B miss_targets", 2),
    ]
    mapped = [                                    # (client, subject, rel, object)
        ("A", "low_battery", Relation.REQUIRES, 1),
        ("A", "low_battery", Relation.CAUSES, 2),
        ("B", "low_power", Relation.REQUIRES, 1),
        ("B", "low_power", Relation.CAUSES, 2),
        ("A", "drone_frozen", Relation.ASSOCIATED_WITH, 1),
        ("B", "quad_stuck", Relation.ASSOCIATED_WITH, 1),
    ]

    log.info("training: %d anchors, %d pooled triples, 600 epochs",
             len(anchors), len(mapped))
    aligner.fit(anchors, mapped, epochs=600, log_every=100)

    ok = True
    with torch.no_grad():
        qa = aligner.logits("A low_battery").argmax(-1).item()
        qb = aligner.logits("B low_power").argmax(-1).item()
        ra = aligner.logits("A drone_frozen").argmax(-1).item()
        rb = aligner.logits("B quad_stuck").argmax(-1).item()
        r01 = aligner.predict_relation(0, 1)
        r02 = aligner.predict_relation(0, 2)
        r31 = aligner.predict_relation(3, 1)
        normed = torch.nn.functional.normalize(aligner.rows, dim=1)
        sim = normed @ normed.T
        max_cos = float(sim[~torch.eye(sim.size(0), dtype=torch.bool)].abs().max())
        mass = torch.stack([aligner.logits(t).softmax(-1).squeeze(0)
                            for t, _ in anchors]).mean(0)

    log.info("agreement: A low_battery -> %d, B low_power -> %d", qa, qb)
    log.info("agreement: A drone_frozen -> %d, B quad_stuck -> %d", ra, rb)
    log.info("relations: (C0,C1)=%s (C0,C2)=%s (C3,C1)=%s", r01, r02, r31)
    log.info("max |cos| between concept rows: %.3f", max_cos)
    log.info("assignment mass: %s", [round(float(m), 2) for m in mass])

    checks = {
        "cross-agent agreement (battery)": qa == qb == 0,
        "cross-agent agreement (stuck)": ra == rb == 3,
        "relation (C0,C1) == REQUIRES": r01 is Relation.REQUIRES,
        "relation (C0,C2) == CAUSES": r02 is Relation.CAUSES,
        "relation (C3,C1) == ASSOCIATED_WITH":
            r31 is Relation.ASSOCIATED_WITH,
        "diversity (max |cos| < 0.9)": max_cos < 0.9,
    }
    for name, passed in checks.items():
        log.info("%-40s %s", name, "PASS" if passed else "FAIL")
        ok = ok and passed
    log.info("RESULT: %s", "ALL PASS" if ok else "FAILURES PRESENT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
