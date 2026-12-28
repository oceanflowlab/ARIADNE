"""Only transport structure and identity/coverage checks; no language heuristics."""
from collections import Counter
from typing import Annotated, Literal
from pydantic import BaseModel, Field


class Judgment(BaseModel):
    claim_index: int = Field(description="One-based position in the fixed claim list")
    answer: Literal["yes", "no", "uncertain"]
    reason: str = ""
    evidence_image_numbers: list[Annotated[int, Field(ge=1)]] = Field(
        default_factory=list,
        description="One-based CURRENT input image numbers actually used for this judgment. "
                    "May be empty; these are image positions, not object IDs.")


class ObjectJudgments(BaseModel):
    proposal_id: int
    judgments: list[Judgment]


class ViewPlan(BaseModel):
    claim_index: int
    tool: Literal["local", "stitch", "render"]
    context_object_ids: list[int] = Field(default_factory=list)
    observation_goal: str = ""
    reason: str = ""


class ObservationPlan(BaseModel):
    claim_index: int
    observation_kind: Literal['individual', 'joint']
    context_object_ids: list[int] = Field(default_factory=list)
    observation_goal: str = ''
    reason: str = ''

    @property
    def tool(self):
        return 'auto'


OUTPUT_TYPES = {"claims": list[str], "batch": list[ObjectJudgments],
                "next": ViewPlan, "verify": list[ObjectJudgments], "final": int}


def duplicates(values):
    return [value for value, count in Counter(values).items() if count > 1]


def check_output(stage, output, payload, image_count=None):
    """Pydantic AI retries invalid candidate IDs, claim coverage and image citations."""
    if stage == "claims":
        if not output or any(not text.strip() for text in output):
            raise ValueError("Return a nonempty list of nonempty natural-language claims.")
        return
    if stage in {"batch", "verify"}:
        expected = set(payload["candidate_ids"])
        got = [row.proposal_id for row in output]
        if set(got) != expected or duplicates(got):
            raise ValueError(f"Candidate coverage: missing {sorted(expected-set(got))}; "
                             f"not requested {sorted(set(got)-expected)}; repeated {duplicates(got)}. "
                             "Return one assessment for each requested candidate.")
        wanted = set(payload["claim_indices"])
        problems = []
        for row in output:
            ids = [item.claim_index for item in row.judgments]
            if set(ids) != wanted or duplicates(ids):
                problems.append(f"object {row.proposal_id}: missing claims {sorted(wanted-set(ids))}, "
                                f"unrequested {sorted(set(ids)-wanted)}, repeated {duplicates(ids)}")
            if image_count is not None:
                for item in row.judgments:
                    invalid = [n for n in item.evidence_image_numbers if n > image_count]
                    if invalid:
                        problems.append(
                            f"object {row.proposal_id}, claim {item.claim_index}: cited image "
                            f"numbers {invalid}, but this call contains {image_count} images. "
                            "Cite current attached images or return an empty citation list")
        if problems:
            raise ValueError("; ".join(problems) + ". Return every requested claim for each object.")
    elif stage == "next":
        if 'fixed_claim_index' in payload and output.claim_index != payload['fixed_claim_index']:
            raise ValueError(f"The claim order is fixed: return claim_index={payload['fixed_claim_index']}.")
        if output.claim_index not in range(1, len(payload["claims"])+1):
            raise ValueError(f"Select an existing claim index from 1 to {len(payload['claims'])}.")
        known = {c["proposal_id"] for c in payload["scene_catalog"]}
        missing = set(output.context_object_ids) - known
        if missing:
            raise ValueError(f"Unknown scene object IDs: {sorted(missing)}. Use listed IDs, "
                             "or leave context_object_ids empty for walls/corners/regions.")
    elif stage == "final" and output not in payload["candidate_ids"]:
        raise ValueError(f"Choose one of the supplied object IDs: {payload['candidate_ids']}.")
