"""Run the actual Zenity launcher under private Xvfb, select both real tasks."""
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

kit=Path(__file__).resolve().parents[1]
out=Path(sys.argv[1]).resolve(); out.mkdir(parents=True,exist_ok=True)
with tempfile.TemporaryDirectory(prefix='smartcam-gui-') as directory:
    runtime=Path(directory); runtime.chmod(0o700)
    read,write=os.pipe()
    xvfb=subprocess.Popen(['Xvfb','-displayfd',str(write),'-screen','0','1280x900x24','-nolisten','tcp'],pass_fds=[write],stderr=subprocess.DEVNULL)
    os.close(write)
    display=':'+os.read(read,32).decode().strip(); os.close(read)
    env=dict(os.environ,DISPLAY=display,XDG_RUNTIME_DIR=directory,WAYLAND_DISPLAY='')
    x11=ctypes.CDLL('libX11.so.6'); xtst=ctypes.CDLL('libXtst.so.6')
    x11.XOpenDisplay.argtypes=[ctypes.c_char_p]; x11.XOpenDisplay.restype=ctypes.c_void_p
    x11.XKeysymToKeycode.argtypes=[ctypes.c_void_p,ctypes.c_ulong]; x11.XKeysymToKeycode.restype=ctypes.c_uint
    xtst.XTestFakeKeyEvent.argtypes=[ctypes.c_void_p,ctypes.c_uint,ctypes.c_int,ctypes.c_ulong]
    x11.XFlush.argtypes=[ctypes.c_void_p]
    x11.XCloseDisplay.argtypes=[ctypes.c_void_p]
    connection=x11.XOpenDisplay(display.encode())
    assert connection
    def key(symbol):
        code=x11.XKeysymToKeycode(connection,symbol)
        xtst.XTestFakeKeyEvent(connection,code,True,0);xtst.XTestFakeKeyEvent(connection,code,False,0)
        x11.XFlush(connection);time.sleep(.15)
    processes=[]
    try:
        for task,downs in [('door',1),('chair',2)]:
            process=subprocess.Popen([str(kit/'scripts/m1_desktop.sh'),'launcher'],env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            processes.append(process);time.sleep(1.5)
            subprocess.run(['ffmpeg','-v','error','-y','-f','x11grab','-video_size','1280x900','-i',display,'-frames:v','1',str(out/f'launcher-{task}.png')],env=env,check=True,timeout=10)
            # Zenity list focus: Home selects Connect M1, then move to the task.
            key(0xff50)
            for _ in range(downs):key(0xff54)
            key(0xff0d)
            time.sleep(.6);key(0xff0d) # acknowledge the selection info dialog
            stdout,stderr=process.communicate(timeout=8)
            assert process.returncode==0,(stdout,stderr)
            assert (runtime/'smartcam-m1/selected-task').read_text().strip()==task
        # Verify the new production preparation and deployment dry-run UI paths.
        for option,downs in [('deploy-dryrun',3),('prepare-production',7)]:
            process=subprocess.Popen([str(kit/'scripts/m1_desktop.sh'),'launcher'],env=dict(env,XDG_CONFIG_HOME=str(runtime/'config')),stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            processes.append(process);time.sleep(1.2)
            key(0xff50)
            for _ in range(downs):key(0xff54)
            key(0xff0d);time.sleep(.7)
            if option=='deploy-dryrun':key(0xff50);key(0xff0d)
            else:
                time.sleep(2);key(0xff0d)
            stdout,stderr=process.communicate(timeout=12)
            assert process.returncode==0,(option,stdout,stderr)
            if option=='deploy-dryrun':assert b'DRY_RUN_NO_SSH' in stdout
            else:
                prepared=Path((runtime/'smartcam-m1/prepared-production').read_text().strip())
                plan=json.loads((prepared/'plan.json').read_text())
                assert plan['task']=='chair' and plan['physical_authorized'] is False
                (out/'prepared-plan.json').write_text(json.dumps(plan,indent=2)+'\n')
        (out/'desktop.json').write_text(json.dumps(dict(status='PASS',actual_launcher=True,
            selected=['door','chair'],deploy_dryrun=True,production_prepared_disarmed=True,private_xvfb=True,robot_connections=0),indent=2)+'\n')
    finally:
        for process in processes:
            if process.poll() is None:process.terminate();process.wait(timeout=3)
        x11.XCloseDisplay(connection)
        xvfb.terminate();xvfb.wait(timeout=3)
