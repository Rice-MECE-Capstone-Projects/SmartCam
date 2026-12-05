#!/usr/bin/python3
"""Stop only this package's exact current processes. Run shutdown-zero afterward."""
import json
import os
from pathlib import Path
import signal
import sys
import time

directory=Path(sys.argv[1] if len(sys.argv)>1 else '/tmp/smartcam-m1')
for name in ('gateway','watchdog','sensors','camera_relay','guardian','rf2o_runtime','target_aux'):
    file=directory/(name+'.pid')
    try:
        saved=json.loads(file.read_text());proc=Path('/proc')/str(saved['pid'])
        current=proc.joinpath('cmdline').read_bytes().decode().split('\0')
        if current==saved['argv']:
            os.kill(saved['pid'],signal.SIGINT)
    except (FileNotFoundError,ProcessLookupError):pass
    except (ValueError,KeyError,TypeError,PermissionError) as error:
        print(f'Could not signal {name}: {error}',file=sys.stderr)
print('Owned nodes signaled. Shutdown-zero remains a separate lifecycle fallback.')
