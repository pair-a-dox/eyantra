from setuptools import find_packages, setup

package_name = 'sc_task4a'

setup(
    name=package_name,
    version='0.10.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/task4a.launch.py']),
        ('share/' + package_name + '/config', ['config/ore_perception.yaml', 'config/sim.yaml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Team 2199',
    maintainer_email='team2199@example.com',
    description='Task 4A ore perception on the real camera',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'ore_perception_4a = sc_task4a.ore_perception_4a:main',
        ],
    },
)
