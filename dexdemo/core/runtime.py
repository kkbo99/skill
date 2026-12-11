import base64
import re
import threading
from uuid import uuid4

from .contracts import SkillRequest
from .operation_store import Episode, OperationStore, digest


def rejected(reason):
    return dict(ok=False, status="rejected", reason=reason, retryable=False)


class Runtime:
    def __init__(self, bridge, registry, path):
        self.bridge, self.registry = bridge, registry
        self.store = OperationStore(path)
        if any(name not in registry.specs or registry.specs[name].moves
               for name in self.store.uncertain_skills()):
            bridge.world.holding = "unknown"
        self.lock = threading.RLock()
        self.active = None
        self.cancelled = False
        self.mode = bridge.config.mode
        self.config_hash = bridge.config.digest()

    def begin(self):
        with self.lock:
            if self.active:
                return rejected("another skill is running")
            self.bridge.begin_task()
            return {"ok": True, "mode": self.mode, "task_id": self.bridge.task.task_id}

    def phase(self, status):
        with self.lock:
            self.store.phase(self.active, status)

    def lifecycle(self, plugin, req, snapshot, plan, validate, execute, observe):
        plugin.check(snapshot, req)
        proposal = plugin.plan(plan, req)
        self.phase("validating")
        checked = validate(proposal)
        self.phase("executing")
        result = plugin.execute(execute, checked)
        self.phase("verifying")
        return plugin.verify(observe, result)

    def run(self, name, args=None, source="agent", request_id=None, image=False):
        b = self.bridge
        args = {} if args is None else args
        if name == "safe_stop":
            reason = args.get("reason") if isinstance(args, dict) else "invalid stop request"
            b.gw.stop(f"safe_stop: {str(reason)[:200]}")
            return dict(skill=name, ok=True, status="succeeded", data={"latched": b.gw.latched})
        if source not in ("agent", "operator") or not self.registry.valid(name, args):
            return {**rejected("unknown skill or arguments"), "skill": name}
        rid = uuid4().hex if request_id is None else request_id
        if not isinstance(rid, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", rid):
            return rejected("invalid request_id")
        op = f"{source}_{rid}"
        req = SkillRequest(name, args, source, rid)
        key = digest([source, name, args])
        with self.lock:
            if name in ("get_operation_status", "cancel_operation"):
                target = args["operation_id"]
                if not target.startswith(source + "_"):
                    return rejected("unknown_operation")
                if name == "get_operation_status":
                    return self.store.lookup(target) or rejected("unknown_operation")
                if target != self.active:
                    return rejected("not_active")
                self.cancelled = True
                b.gw.stop("operation cancelled")
                return dict(ok=True, status="accepted", operation_id=target)
            old = self.store.lookup(op, key)
            if old:
                return old
            if self.active:
                return rejected("another skill is running")
            self.store.reserve(Episode(op, b.task.task_id, name, self.mode, self.config_hash, key))
            self.active = b.task.operation_id = op
            self.cancelled = False
        try:
            b.last_image = None
            spec = self.registry.specs[name]
            self.phase("planning" if name in self.registry.plugins else "executing")
            out = b.dispatch(req, spec, self.registry.plugins.get(name))
            with self.lock:
                if self.cancelled:
                    out.update(ok=False, status="cancelled", reason="cancelled", retryable=False)
                b.world.revision += 1
                reason = out.get("reason") or ""
                verified = out["ok"] and b.is_verified(name)
                out.update(schema_version="1.0", operation_id=op, task_id=b.task.task_id, mode=self.mode,
                           verified=verified, verification_level=self.mode if self.mode in ("mock", "simulation") else "unclassified",
                           evidence_ids=["ev_" + op], world_revision=b.world.revision,
                           reason_code=reason.partition(":")[0] or None)
                out.setdefault("data", {})
                saved = self.store.finish(op, out)
                if image and b.last_image:
                    saved["image_jpeg"] = base64.b64encode(b.last_image).decode()
                return saved
        except Exception:
            if spec.moves:
                b.gw.stop("operation outcome uncertain")
            raise
        finally:
            with self.lock:
                self.active = None
