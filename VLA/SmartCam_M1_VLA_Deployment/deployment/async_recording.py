"""Bounded newest-frame recording. Encoding never runs on the ROS executor."""
from queue import Queue, Full, Empty
from threading import Thread
import time

class LatestRecorder:
    def __init__(self,writer,render,capacity=2,on_frame=None):
        self.writer,self.render=writer,render
        self.queue=Queue(maxsize=capacity);self.dropped=0;self.frames=0
        self.error=None;self.last_frame_ros_ns=0;self.canvas=None;self.running=True
        self.on_frame=on_frame
        self.thread=Thread(target=self.run,daemon=True);self.thread.start()
    def offer(self,item):
        try:self.queue.put_nowait(item)
        except Full:
            try:self.queue.get_nowait();self.dropped+=1
            except Empty:pass
            try:self.queue.put_nowait(item)
            except Full:self.dropped+=1
    def run(self):
        try:
            while self.running or not self.queue.empty():
                try:item=self.queue.get(timeout=.05)
                except Empty:continue
                canvas=self.render(item)
                if self.writer.poll() is not None:raise RuntimeError('encoder_exited')
                self.writer.stdin.write(canvas.tobytes())
                self.frames+=1;self.canvas=canvas;self.last_frame_ros_ns=time.time_ns()
                if self.on_frame:self.on_frame(item,self.frames-1,self.last_frame_ros_ns)
        except Exception as error:self.error=str(error)
    def close(self):
        self.running=False;self.thread.join(timeout=2)
        if self.thread.is_alive():
            self.error=self.error or 'encoder_drain_timeout';self.writer.kill()
            self.thread.join(timeout=1)
        try:self.writer.stdin.close()
        except (BrokenPipeError,ValueError):pass
        try:self.writer.wait(timeout=3)
        except Exception:self.writer.kill();self.writer.wait()
