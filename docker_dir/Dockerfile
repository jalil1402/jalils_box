# ==========================================
# Base Image
# ==========================================
FROM ubuntu:20.04

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Etc/UTC

# ==========================================
# System Dependencies
# ==========================================
RUN apt-get update && apt-get install -y \
    curl \
    gnupg2 \
    lsb-release \
    build-essential \
    git \
    wget \
    xauth \
    python3 \
    python3-pip \
    python3-dev \
    python3-venv \
    python3-setuptools \
    python3-wheel \
    && rm -rf /var/lib/apt/lists/*

# ==========================================
# Install ROS Noetic
# ==========================================
RUN echo "deb http://packages.ros.org/ros/ubuntu $(lsb_release -sc) main" \
    > /etc/apt/sources.list.d/ros1.list

RUN curl -s https://raw.githubusercontent.com/ros/rosdistro/master/ros.asc | apt-key add -

RUN apt-get update && apt-get install -y \
    ros-noetic-desktop-full \
    ros-noetic-gazebo-ros \
    ros-noetic-gazebo-plugins \
    ros-noetic-turtlebot3-teleop \
    ros-noetic-smach \
    ros-noetic-smach-ros \
    ros-noetic-xacro \
    ros-noetic-tf2-tools \
    python3-rosdep \
    python3-catkin-tools \
    && rm -rf /var/lib/apt/lists/*

# ==========================================
# Initialize rosdep
# ==========================================
RUN rosdep init || true
RUN rosdep update

# ==========================================
# Python Setup
# ==========================================
RUN python3 -m pip install --upgrade pip

# Install normal Python packages from PyPI
RUN pip3 install \
    numpy==1.24.4 \
    matplotlib \
    pandas \
    pillow \
    gymnasium==1.0.0 \
    stable-baselines3==2.4.1 \
    sympy \
    networkx \
    cloudpickle

# Install Torch CPU from official PyTorch index
RUN pip3 install torch==2.4.1+cpu \
    --index-url https://download.pytorch.org/whl/cpu

# ==========================================
# Setup ROS Environment
# ==========================================
RUN echo "source /opt/ros/noetic/setup.bash" >> /root/.bashrc

# ==========================================
# Create Catkin Workspace
# ==========================================
WORKDIR /root/catkin_ws
RUN mkdir -p src
RUN /bin/bash -c "source /opt/ros/noetic/setup.bash && catkin_make"

# ==========================================
# Default Command
# ==========================================
CMD ["/bin/bash"]
