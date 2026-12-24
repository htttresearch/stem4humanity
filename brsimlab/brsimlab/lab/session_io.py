"""JSONL training transport for callers outside the simulator process."""

import json
import sys

from brsimlab.chassis.contracts import EpisodeAction


def serve(session, reader=None, writer=None):
    reader = sys.stdin if reader is None else reader
    writer = sys.stdout if writer is None else writer
    methods = {
        "describe": session.describe, "start_train": session.start_train, "observe": session.observe,
        "snapshot": session.snapshot, "fork": session.fork, "export_trajectory": session.export_trajectory,
        "step": session.step, "validate": session.validate,
        "close_episode": session.close_episode, "close_snapshot": session.close_snapshot,
    }
    for line in reader:
        try:
            request = json.loads(line)
            if not isinstance(request, dict):
                raise ValueError("Request must be an object")
            name = request["method"]
            params = request.get("params", {})
            if not isinstance(params, dict):
                raise ValueError("params must be an object")
            if name == "step" and "action" in params:
                params["action"] = EpisodeAction(**params["action"])
            if name == "export_trajectory" and "path" in params:
                raise ValueError("Write the returned trajectory on the client")
            response = {"result": methods[name](**params)}
        except (KeyError, ValueError, TypeError, RuntimeError, TimeoutError, OSError) as exc:
            response = {"error": str(exc)}
        print(json.dumps(response, ensure_ascii=False, allow_nan=False), file=writer, flush=True)
