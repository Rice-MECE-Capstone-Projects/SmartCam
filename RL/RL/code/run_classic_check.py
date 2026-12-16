import os,sys,subprocess,time,json,signal
from pathlib import Path
root=Path(__file__).resolve().parents[2];out=Path(__file__).resolve().parents[1]/'runs'/'classic_portability_check'
env=os.environ.copy();env.update(ROS_DOMAIN_ID='92',ROS_LOCALHOST_ONLY='1',GAZEBO_MASTER_URI='http://127.0.0.1:11392',GAZEBO_MODEL_DATABASE_URI='',IGN_PARTITION='mentorpi_classic_audit',ROS_LOG_DIR=str(out/'ros_logs'),GAZEBO_LOG_PATH=str(out/'gazebo_logs'),XDG_CACHE_HOME=str(out/'cache'),XDG_CONFIG_HOME=str(out/'config'),TMPDIR=str(out/'tmp'),PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',MPLCONFIGDIR=str(out/'config'),LIBGL_ALWAYS_SOFTWARE='1')
ps=[]
def start(name,args):
 p=subprocess.Popen(args,env=env,cwd=root,stdout=(out/(name+'.log')).open('w'),stderr=subprocess.STDOUT,start_new_session=True);ps.append(p);return p
try:
 out.mkdir(parents=True,exist_ok=True)
 server=start('gzserver',['gzserver','--verbose','-s','libgazebo_ros_init.so','-s','libgazebo_ros_factory.so',str(out/'stage2_local.world'),'--ros-args','--params-file',str(out/'gazebo_params.yaml'),'--'])
 spawn=start('spawn',['/usr/bin/python3','/opt/ros/humble/lib/gazebo_ros/spawn_entity.py','-entity','mentorpi','-file',str(out/'mentorpi_local.urdf'),'-z','.15','-timeout','90'])
 spawn.wait(timeout=110)
 if spawn.returncode:raise RuntimeError('Robot spawn failed; see spawn.log')
 print('CLASSIC ROBOT SPAWNED',flush=True)
 check=start('evaluation',[str(root/'bin/python'),'-B','-u',str(root/'my_work/code/evaluate_saved_policy.py')])
 code=check.wait(timeout=900);print('EVALUATION EXIT',code,flush=True)
finally:
 for p in reversed(ps):
  if p.poll() is None:
   os.killpg(p.pid,signal.SIGTERM)
   try:p.wait(timeout=15)
   except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
