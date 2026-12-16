import math,time,rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
rclpy.init();n=Node('mentorpi_square_demo');pub=n.create_publisher(Twist,'/demo/cmd_vel',10)
state={};goals=[(1.,0.),(1.,1.),(0.,1.),(0.,0.)];index=0
def odom(m):
 p=m.pose.pose.position;q=m.pose.pose.orientation
 state.update(x=p.x,y=p.y,yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)),received=time.monotonic())
sub=n.create_subscription(Odometry,'/demo/odom',odom,10)
start=time.monotonic();lastlog=0
try:
 while rclpy.ok() and time.monotonic()-start<150:
  rclpy.spin_once(n,timeout_sec=.05);cmd=Twist()
  if state and time.monotonic()-state['received']<1:
   x,y=goals[index];dx=x-state['x'];dy=y-state['y'];d=math.hypot(dx,dy)
   if d<.12:
    print('Reached waypoint',index+1,flush=True);index=(index+1)%4
   else:
    e=math.atan2(math.sin(math.atan2(dy,dx)-state['yaw']),math.cos(math.atan2(dy,dx)-state['yaw']))
    cmd.angular.z=max(-.65,min(.65,1.8*e));cmd.linear.x=min(.18,.6*d)*max(0.,math.cos(e)) if abs(e)<.6 else 0.
  pub.publish(cmd)
  if time.monotonic()-lastlog>5:
   print('state',state,'target',index+1,flush=True);lastlog=time.monotonic()
finally:
 for _ in range(10):pub.publish(Twist());time.sleep(.05)
 n.destroy_node();rclpy.shutdown()
