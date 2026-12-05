"""Bounded resource faults; no real disk filling and no robot connection."""
import argparse
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from record_readonly_m1 import record, video_writer

with tempfile.TemporaryDirectory() as temporary:
    root=Path(temporary)
    with patch('record_readonly_m1.shutil.disk_usage',return_value=SimpleNamespace(free=19*1024**3)):
        try:record(SimpleNamespace(output=root/'blocked'))
        except RuntimeError as error:assert str(error)=='disk_space_below_20_GiB'
        else:raise AssertionError('Low disk did not block startup')
    assert not (root/'blocked').exists()
    process=video_writer(root/'missing-parent/video.mp4')
    process.stdin.close()
    assert process.wait(timeout=5)!=0,'Recorder startup failure was not detected'
print(json.dumps(dict(status='PASS',low_disk_simulated_GiB=19,model_not_started=True,
                     actual_ffmpeg_start_failure_detected=True,physical_messages=0)))
