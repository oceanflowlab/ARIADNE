"""Persist model judgments literally; no evidence gates or semantic classifiers."""
from copy import deepcopy


class GroundingState:
    def __init__(self, record, recorder):
        self.record, self.recorder = record, recorder
        self.candidates = {c["proposal_id"]: c for c in record["candidates"]}
        self.remaining = list(self.candidates)
        self.claims = ()
        self.judgments = {pid: {} for pid in self.candidates}
        self.eliminated = {}
        self.views = {}
        self.tool_history = []
        self.identity_state = {}

    def snapshot(self):
        return {"claims": list(self.claims), "remaining_ids": list(self.remaining),
                "judgments": deepcopy(self.judgments), "eliminated": deepcopy(self.eliminated),
                "view_ids": list(self.views), "tool_history": deepcopy(self.tool_history)}

    def set_claims(self, claims):
        before = self.snapshot()
        self.claims = tuple(claims)
        self.judgments = {pid: {i: {"answer": "not_checked", "reason": "Not yet examined"}
                                    for i in range(1, len(self.claims)+1)} for pid in self.candidates}
        self.recorder.transition("claims_created_once", before, self.snapshot())

    def apply(self, assessments, stage, images):
        before = self.snapshot()
        for assessment in assessments:
            for item in assessment.judgments:
                self.judgments[assessment.proposal_id][item.claim_index] = {
                    "answer": item.answer, "reason": item.reason, "stage": stage,
                    "provided_view_ids": [v["view_id"] for v in images],
                    "evidence_image_numbers": list(item.evidence_image_numbers),
                    "evidence_view_ids": list(dict.fromkeys(
                        images[n-1]["view_id"] for n in item.evidence_image_numbers))}
        self.recorder.transition("model_judgments_recorded", before, self.snapshot())

    def filter_remaining(self):
        before = self.snapshot()
        for pid in self.remaining:
            rejected = [i for i, result in self.judgments[pid].items() if result["answer"] == "no"]
            if rejected:
                self.eliminated[pid] = rejected
        self.remaining = [pid for pid in self.remaining if pid not in self.eliminated]
        self.recorder.transition("execute_explicit_model_no", before, self.snapshot())

    def observation(self, result):
        before = self.snapshot()
        self.identity_state = result.get("identity_state", self.identity_state)
        for view in result.get("views", []):
            self.views[view["view_id"]] = view
        self.tool_history.append({"tool": result["tool"], "status": result["status"],
            "reason": result.get("reason", ""), "view_ids": [v["view_id"] for v in result.get("views", [])],
            "coverage": result.get("diagnostics", {}).get("evidence_type")})
        execution=result.get('diagnostics',{}).get('proposal_execution')
        if execution is not None:
            self.tool_history[-1].update(recommendation_executed=execution['executed'],
                                          recommended_action_id=execution['action_id'])
        actions=result.get('diagnostics',{}).get('action_observations')
        if actions is not None:
            self.tool_history[-1].update(
                action_observations=deepcopy(actions),
                recommendation_executed=all(action['recommendation_executed'] for action in actions),
                image_merge=deepcopy(result.get('diagnostics',{}).get('image_merge',{})))
        self.recorder.transition("observation_received", before, self.snapshot())

    def result(self, proposal_id, stop_reason):
        output = {"proposal_id": proposal_id, "box": self.candidates[proposal_id]["box"],
                  "status": "prediction", "stop_reason": stop_reason, **self.snapshot(),
                  "filter_trace": self.record.get("filter_trace", {})}
        self.recorder.finish(output)
        return output
