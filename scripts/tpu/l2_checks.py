"""L2 measurement harness (no computation change). Imported by log_wrapper.py when COFI_L2_STEP is set.

At optimizer step K = COFI_L2_STEP (counted per stage):
  (c) records the device type of every model / teacher / L0-module parameter and buffer, every optimizer-state
      tensor and every batch tensor after _prepare_inputs;
  (a) runs a TorchDispatchMode audit over steps K..K+4 (whole loop iterations: L0 sampling, forward, backward,
      clipping, optimizer steps), counting every ATen op by whether it touches a CPU tensor, plus host syncs
      (aten::_local_scalar_dense) and TPU->CPU copies; and a torch.profiler trace of steps K+10..K+13.
  (d) prints the number of examples consumed by every evaluation.
Output: L2JSON lines in the log and <output_dir>/l2_checks.json.
"""
import json
import os
import time
import traceback
from collections import Counter

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

K = int(os.environ.get("COFI_L2_STEP", "0"))
AUDIT_STEPS = 5
PROF_START, PROF_STEPS = K + 10, 4


def _devs(tensors):
    return sorted({t.device.type for t in tensors if isinstance(t, torch.Tensor)})


class _Audit(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = Counter()
        self.cpu_ops = Counter()
        self.syncs = Counter()
        self.origins = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        name = str(func.overloadpacket.__name__)
        ins = [a for a in tree_flatten((args, kwargs))[0] if isinstance(a, torch.Tensor)]
        outs = [a for a in tree_flatten(out)[0] if isinstance(a, torch.Tensor)]
        self.ops[name] += 1
        in_devs, out_devs = set(_devs(ins)), set(_devs(outs))
        if "cpu" in in_devs or "cpu" in out_devs:
            kind = "h2d" if ("cpu" in in_devs and "tpu" in out_devs) else ("d2h" if ("tpu" in in_devs and "cpu" in out_devs) else "cpu")
            self.cpu_ops[f"{name}[{kind}]"] += 1
            # the innermost frame outside torch internals, to attribute the CPU op to its caller
            fr = [f for f in traceback.extract_stack()[:-1] if "/torch/" not in f.filename or "/torch/optim/" in f.filename]
            if fr:
                self.origins[f"{name}[{kind}] @ {os.path.basename(fr[-1].filename)}:{fr[-1].lineno} {fr[-1].name}"] += 1
            if kind == "d2h":
                self.syncs[f"{name}[d2h]"] += 1
        if name == "_local_scalar_dense":
            self.syncs[name] += 1
        return out


def install(trainer_cls):
    state = {"audit": None, "prof": None, "report": {}}
    orig_step, orig_prep, orig_pred = trainer_cls.training_step, trainer_cls._prepare_inputs, trainer_cls.prediction_loop

    def emit(self, key, val):
        state["report"][key] = val
        print("L2JSON " + json.dumps({key: val}, default=str), flush=True)
        try:
            with open(os.path.join(self.args.output_dir, "l2_checks.json"), "w") as f:
                json.dump(state["report"], f, default=str, indent=1)
        except Exception:
            pass

    def prep(self, inputs):
        out = orig_prep(self, inputs)
        if getattr(self, "global_step", -1) == K and "batch_devices" not in state["report"]:
            emit(self, "batch_devices", {k: v.device.type for k, v in out.items() if isinstance(v, torch.Tensor)})
        return out

    def step(self, model, inputs):
        gs = self.global_step
        if gs == K and state["audit"] is None:
            groups = {"model": list(model.parameters()) + list(model.buffers())}
            if self.teacher_model is not None:
                groups["teacher"] = list(self.teacher_model.parameters()) + list(self.teacher_model.buffers())
            if self.l0_module is not None:
                groups["l0_module"] = list(self.l0_module.parameters())
            for n in ("optimizer", "l0_optimizer", "lagrangian_optimizer"):
                opt = getattr(self, n, None)
                if opt is not None:
                    groups[n + "_state"] = [t for st in opt.state.values() for t in st.values() if isinstance(t, torch.Tensor)]
            emit(self, "param_devices", {g: dict(Counter(t.device.type for t in ts)) for g, ts in groups.items()})
            emit(self, "matmul_precision", torch.get_float32_matmul_precision())
            emit(self, "dtypes", {"model": dict(Counter(str(p.dtype) for p in model.parameters()))})
            state["audit"] = _Audit()
            state["audit"].__enter__()
        elif state["audit"] is not None and gs == K + AUDIT_STEPS and "audit" not in state["report"]:
            a = state["audit"]
            a.__exit__(None, None, None)
            emit(self, "audit", {"steps": [K, K + AUDIT_STEPS - 1], "total_ops": sum(a.ops.values()),
                                 "ops_touching_cpu": dict(a.cpu_ops), "host_syncs": dict(a.syncs),
                                 "cpu_op_origins": dict(a.origins)})
        if gs == PROF_START and state["prof"] is None:
            state["prof"] = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True)
            state["prof"].__enter__()
        elif state["prof"] is not None and gs == PROF_START + PROF_STEPS and "profiler" not in state["report"]:
            p = state["prof"]
            p.__exit__(None, None, None)
            path = os.path.join(self.args.output_dir, "profiler_trace.json")
            p.export_chrome_trace(path)
            ka = p.key_averages()
            emit(self, "profiler", {"steps": [PROF_START, PROF_START + PROF_STEPS - 1], "trace": path,
                                    "top_ops": [(e.key, e.count) for e in sorted(ka, key=lambda e: -e.count)[:40]],
                                    "local_scalar_dense": sum(e.count for e in ka if e.key == "aten::_local_scalar_dense")})
        return orig_step(self, model, inputs)

    def pred(self, dataloader, description, prediction_loss_only=None):
        out = orig_pred(self, dataloader, description, prediction_loss_only)
        n = None if out.predictions is None else int(out.predictions.shape[0])
        bad = None if out.predictions is None else int((~torch.isfinite(torch.as_tensor(out.predictions))).sum())
        print("L2JSON " + json.dumps({"eval_examples": n, "eval_nonfinite_logits": bad, "global_step": getattr(self, "global_step", None)}), flush=True)
        return out

    trainer_cls.training_step, trainer_cls._prepare_inputs, trainer_cls.prediction_loop = step, prep, pred
