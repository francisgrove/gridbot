from setuptools import find_packages, setup
from glob import glob
import os

package_name = "gridbot"


# helper to allow for easy import of models (as they come in their own folders)
def package_files(directory):
    paths = []
    for path, directories, filenames in os.walk(directory):
        for filename in filenames:
            paths.append(os.path.join(path, filename))
    return paths


assets = []
for directory in ["assets/worlds", "assets/grids", "assets/grid_template"]:
    for file in package_files(directory):
        # marker prints are only for printing, the sim doesn't need them
        if "print" in file.split(os.sep):
            continue
        dest = os.path.join("share", package_name, os.path.dirname(file))
        assets.append((dest, [file]))


setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (
            os.path.join("share", package_name, "launch"),
            glob(os.path.join("launch", "*launch.py*")),
        ),
        (
            os.path.join("share", package_name, "description"),
            glob(os.path.join("description", "*")),
        ),
        (
            os.path.join("share", package_name, "config"),
            glob(os.path.join("config", "*")),
        ),
    ]
    + assets,
    install_requires=["setuptools", "gpiozero", "opencv-python"],
    zip_safe=True,
    maintainer="Francis",
    maintainer_email="francis.grove@pm.me",
    description="TODO: Package description",
    license="Apache-2.0",
    extras_require={
        "test": [
            "pytest",
        ],
    },
    entry_points={
        "console_scripts": [
            "grid_processor = gridbot.grid_processor:main",
            "grid_processor_debug = gridbot.grid_processor_debug:main",
            "route_navigator = gridbot.route_navigator:main",
            "motor_driver = gridbot.motor_driver:main",
            "map_generator = gridbot.service_map_generator:main",
            "route_generator = gridbot.service_route_generator:main",
            "camera_controller = gridbot.service_camera_controller:main",
            "distance_measurer = gridbot.distance_measurer:main",
            "route_evaluator = gridbot.route_evaluator:main",
        ],
    },
)
