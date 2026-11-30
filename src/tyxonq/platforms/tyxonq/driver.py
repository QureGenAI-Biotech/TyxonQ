from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Union
from dataclasses import dataclass
from uuid import uuid4

import requests

from ...devices.hardware.session import get_token
from .manifest import API_VERSION, BASE_URL


@dataclass
class TyxonQTask:
    def __init__(self, id: str, device: str,status: str, task_info: None,async_result: bool):
        self.id = id
        self.device = device
        self._result = None
        self.task_info = None
        self.async_result = True
        self.status = status
        self.result_metadata = None

    # Normalize: expose get_result(wait=...) for compatibility with examples
    def get_result(self, token: Optional[str] = None, *, wait: bool = True, poll_interval: float = 2.0, timeout: float = 60.0) -> Dict[str, Any]:
        if not wait:
            info = get_task_details(self, token)
            return info
        else:
            if bool(self.async_result):
                import time as _t
                start = _t.perf_counter()
                while True:
                    info = get_task_details(self, token)
                    state = str(info.get("uni_status", "completed")).lower()
                    if state in ("done", "completed", "success", "finished"):
                        break
                    if (_t.perf_counter() - start) >= timeout:
                        break
                    _t.sleep(max(0.05, poll_interval))
                return info
                    
        return get_task_details(self, token)


def _endpoint(cmd: str) -> str:
    base = BASE_URL
    ver = API_VERSION
    return f"{base}api/{ver}/{cmd}"


def _headers(token: Optional[str]) -> Dict[str, str]:
    tok = token or get_token(provider="tyxonq") or "ANY;0"
    return {"Authorization": f"Bearer {tok}"}


def list_devices(token: Optional[str] = None, **kws: Any) -> List[str]:
    url = _endpoint("devices/list")
    r = requests.post(url, json=kws, headers=_headers(token), timeout=15)
    r.raise_for_status()
    data = r.json()
    devs = [d["id"] for d in data.get("devices", [])]
    return [f"tyxonq::{d}" for d in devs]


def list_properties(device: str, token: Optional[str] = None) -> Dict[str, Any]:
    url = _endpoint("devices/list")
    r = requests.post(url, json={}, headers=_headers(token), timeout=15)
    r.raise_for_status()
    data = r.json()
    if "devices" not in data:
        raise ValueError(f"No device details for {device}")
    
    device_list=[]
    for dev in data["devices"]:
        dev.pop('memo')
        device_list.append(dev)
    return device_list


def run(*args,**kwargs):
    return submit_task(*args,**kwargs)

def submit_task(
    device: str,
    token: Optional[str] = None,
    *,
    source: Optional[Union[str, Sequence[str]]] = None,
    shots: Union[int, Sequence[int]] = 1024,
    lang: str = "OPENQASM",
    **kws: Any,
) -> List[TyxonQTask]:
    # Homebrew 门线路统一接收 OpenQASM 2 字符串。
    dev = device.split("::")[-1]
    
    if dev in ("homebrew_s2", "homebrew_s3"):
        # Normalize source to list for uniform validation
        sources_to_validate = source if isinstance(source, (list, tuple)) else [source]
        
        for src in sources_to_validate:
            if not isinstance(src, str):
                raise TypeError(
                    f"{dev} requires QASM2 source code (str), got {type(src).__name__}"
                )
            if "qreg" not in src or "creg" not in src:
                raise ValueError(
                    f"{dev} source must be valid QASM2 format (must contain qreg/creg)"
                )
    
    # Minimal pass-through; compilation handled elsewhere
    url = _endpoint("tasks/submit_task")
    payload: Any
    if isinstance(source, (list, tuple)):
        if not isinstance(shots, (list, tuple)):
            shots = [shots for _ in source]
        payload = [
            {"device": dev, "shots": int(sh), "source": s, "version": "1", "lang": lang}
            for s, sh in zip(source, shots)
        ]
    else:
        payload = {"device": dev, "shots": int(shots), "source": source, "version": "1", "lang": lang}


    r = requests.post(url, json=payload, headers=_headers(token), timeout=30)
    r.raise_for_status()
    data = r.json()
    """
    {'id': 'xxxxxx', 'job_name': 'xxxxx', 'status': '处理中', 'user_id': 'xxxxx', 'success': True, 'error': None}
    """
    """
    {'success': False, 'error': 'Submit Task Failed'}
    """
    if data.get('error'):
        # On error, attempt to fetch device properties for diagnostics
        info: Dict[str, Any] = {"error": data, "device": device}
        try:
            props = list_properties(device, token)
            info['device_status'] = props
        except Exception:
            pass
        raise RuntimeError('tyxonq execution error: ' + str(info))
    return [TyxonQTask(id=data.get("id", str(uuid4())), device=device, status=data.get('status','submitted'),task_info=data,async_result=True)]



def get_task_details(task: TyxonQTask, token: Optional[str] = None) -> Dict[str, Any]:
    url = _endpoint("tasks/detail")
    r = requests.post(url, json={"task_id": task.id}, headers=_headers(token), timeout=15)
    r.raise_for_status()
    data = r.json()
    """
    https://github.com/QureGenAI-Biotech/TyxonQ/blob/main/docs/source/cloud_services/tyxonq_cloud_api.md
    {
        "success": true,
        "task": {
            "id": "<JOB_ID>",
            "queue": "quregenai.lab",
            "device": "homebrew_s2?o=3",
            "qubits": 2,
            "depth": 3,
            "state": "completed",
            "shots": 100,
            "at": 1754275505649825,
            "ts": {
                "completed": 1754275505649825,
                "pending": 1754275502265270,
                "scheduled": 1754275502260031
            },
            "md5": "f31a82f44a53bc8fa6e08ef0c6a34d53",
            "runAt": 1754275488761744,
            "runDur": 2532053,
            "atChip": 1754275446369691,
            "durChip": 120185,
            "result": {
                "00": 33,
                "01": 2,
                "10": 4,
                "11": 61
            },
            "task_type": "quantum_api"
        }
    }
    """
    #homebrew pulse return
    """
    {'success': True, 
    'task': 
        {'id': '<JOB_ID>', 
        'queue': 'quregenai.lab', 
        'device': 'homebrew_s2', 
        'qubits': 1, 
        'state': 'failed', 
        'shots': 1024, 
        'at': 1762078708941334, 
        'ts': {...}, 
        'err': "QOS: 0: GRAMMARERROR[0000]: syntax error: {1016}  , got '/...ion environment\n      | ^\n    4 | CAL {\n\n\n', 
        'md5': '2e1f8c79edd5ae8344c231699f614ea9', 
        'task_type': 'quantum_api'}
    }
    """
    # Normalize to unified structure expected downstream
    task_detail = data.get('task', {})
    counts = task_detail.get('result', {}) or data.get('result', {})
    shots = task_detail.get('shots') or data.get('shots')
    out = {
        'result': counts,
        'result_meta': {
            'shots': shots,
            'device': task_detail.get('device') or task.device,
            'raw': data,
        },
        'uni_status':task_detail.get('state', 'failed'),
        'error':task_detail.get('err','')
    }
    return out


def remove_task(task: TyxonQTask, token: Optional[str] = None) -> Dict[str, Any]:
    url = _endpoint("task/remove")
    r = requests.post(url, json={"id": task.id}, headers=_headers(token), timeout=15)
    r.raise_for_status()
    return r.json()
