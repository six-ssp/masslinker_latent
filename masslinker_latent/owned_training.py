"""Idle-card launch followed by observation of only our own Popen child.

The launch guard still verifies the physical GPU and continuous quiet period.
After launch, another user's memory allocation is not an error in our training.
Actual OOM/errors terminate the child naturally; interruptions stop only this
owned child and retain its checkpoint. There is never an automatic retry loop.
"""
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def run_owned_training(guard, command, env, checkpoint_pins=None):
    task = Path(guard.TASK)
    activation = task/'training_started_once.json'
    if activation.exists() or guard.GPU_STOP.exists():
        raise RuntimeError('Prior activation or stop requires a separate explicit continuation')
    pins = checkpoint_pins or {}
    def verify():
        for path, expected in pins.items():
            if Path(path).is_symlink() or guard.checkpoint_digest(path) != expected:
                raise RuntimeError('Bound checkpoint changed before launch')
    verify()
    child, previous = None, {}
    try:
        for sig in (signal.SIGTERM, signal.SIGINT):
            previous[sig] = signal.signal(sig, guard.interrupted)
        baseline = guard.wait_for_idle()
        verify()
        with activation.open('x') as f:
            json.dump(dict(command=command, gpu_index=guard.GPU_INDEX, gpu_uuid=guard.GPU_UUID,
                idle_baseline=baseline, unix=time.time(), checkpoint_pins=pins,
                runtime_policy='Observe own child exit; no stop based on global free memory or foreign contexts',
                automatic_restart=False), f)
        parent = os.getpid()
        with (task/'training.log').open('a') as log:
            child = subprocess.Popen(command, cwd=guard.ROOT,
                env={**env, 'CUDA_VISIBLE_DEVICES': guard.GPU_UUID},
                preexec_fn=lambda: guard.child_policy(parent), stdout=log, stderr=subprocess.STDOUT)
        guard.OWN_TRAINING_PID = child.pid
        child._masslinker_identity = guard.process_identity(child.pid)
        guard.status('training', training_pid=child.pid,
            runtime_policy='Own child liveness and actual errors; no foreign-process actions')
        while child.poll() is None:
            time.sleep(2)
        if child.returncode:
            raise RuntimeError(f'Own training exited {child.returncode}; retain checkpoint and wait')
    except BaseException as exc:
        guard.record_stop(f'{type(exc).__name__}: {exc}')
        guard.stop_own(child)
        raise
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
