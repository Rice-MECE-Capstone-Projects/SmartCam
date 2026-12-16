import os,sys,json,time,traceback,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root));out=Path(__file__).resolve().parents[1]/'runs'/'classic_portability_check';out.mkdir(parents=True,exist_ok=True)
result={}
try:
 for name in ['numpy','torch','gymnasium','stable_baselines3','rclpy']:
  start=time.monotonic();m=__import__(name);result[name]={'version':getattr(m,'__version__','unknown'),'seconds':time.monotonic()-start};print('IMPORT',name,result[name],flush=True)
 from stable_baselines3 import PPO
 import numpy as np
 path=root/'runs/20261002T011638_519121Z_stage2_static_train/best.zip'
 result['model_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
 model=PPO.load(str(path),device='cpu');print('MODEL LOADED',model.observation_space,model.action_space,flush=True)
 obs=np.ones(30,dtype=np.float32);obs[24:]=[.4,0,0,0,0,1]
 action,_=model.predict(obs,deterministic=True);result['inference']={'observation_shape':list(model.observation_space.shape),'action':action.tolist()};print('INFERENCE',result['inference'],flush=True)
 (out/'runtime_probe.json').write_text(json.dumps(result,indent=2))
 from stage2_training import evaluate_stage2
 for task,assist in [('front',False),('blocked',True),('double',True)]:
  print('START EVALUATION',task,'terminal_assistance',assist,flush=True)
  summary=evaluate_stage2(model,task=task,max_steps=500,episodes=1,seed=4000000,directory=out/('classic_'+task),terminal_assistance=assist)
  result[task]={'success_rate':summary['success_rate'],'collision_rate':summary['collision_rate'],'assistance_fraction':summary['assistance_fraction'],'episode':summary['episodes'][0]}
  (out/'evaluation_result.json').write_text(json.dumps(result,indent=2))
except BaseException as e:
 result['error']=repr(e);traceback.print_exc();(out/'evaluation_result.json').write_text(json.dumps(result,indent=2));raise
