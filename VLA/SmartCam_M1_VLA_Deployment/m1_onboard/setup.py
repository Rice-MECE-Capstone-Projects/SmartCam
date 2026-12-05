from glob import glob
from setuptools import setup

setup(name='smartcam_m1',version='1.0.0',
    packages=['smartcam_m1','smartcam_m1.low_level'],
    # Reuse the existing tested algorithms; no second PID/kinematics implementation.
    package_dir={'smartcam_m1.low_level':'../low_level'},
    data_files=[('share/ament_index/resource_index/packages',['resource/smartcam_m1']),
        ('share/smartcam_m1',['package.xml']),('share/smartcam_m1/launch',glob('launch/*.py')),
        ('share/smartcam_m1/config',glob('config/*'))],
    install_requires=['setuptools'],zip_safe=False,
    entry_points={'console_scripts':['camera_relay = smartcam_m1.camera_relay:main','sensors = smartcam_m1.sensors:main','gateway = smartcam_m1.gateway:main',
        'watchdog = smartcam_m1.watchdog:main','guardian = smartcam_m1.guardian:main','target_aux = smartcam_m1.target_aux:main',
        'diagnostics = smartcam_m1.diagnostics:main','rf2o_runtime = smartcam_m1.rf2o_runtime:main','zero = smartcam_m1.zero:main']})
