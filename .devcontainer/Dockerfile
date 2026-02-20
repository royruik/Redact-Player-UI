# base image - pytorch with cuda and cudnn
FROM nvcr.io/nvidia/pytorch:25.03-py3

# Set working directory
WORKDIR /my_installs

# Prevent interactive apt installs
ENV DEBIAN_FRONTEND=noninteractive

# remove opencv (without ffmpeg)
RUN apt-get update && apt-get purge -y '*opencv*' && \
    apt-get autoremove -y && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

RUN rm -rf /usr/local/lib/python3.*/dist-packages/cv2* && \
    rm -rf /usr/lib/python3/dist-packages/cv2* && \
    rm -rf /usr/local/lib/libopencv* && \
    rm -rf /usr/local/lib/cmake/opencv*

# Install system utilities (optional, useful for development)
RUN apt-get update && apt-get install -y \
    --no-install-recommends \
    ca-certificates \
    build-essential \
    python3-tk tk-dev \
    x11-apps libx11-6 \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgl1 \
    ffmpeg \
    libavcodec-dev \
    libavformat-dev \
    libavutil-dev \
    libswscale-dev \
    libswresample-dev \
    libavdevice-dev \
    pkg-config && \
    apt-get remove -y python3-opencv && \
    rm -rf /var/lib/apt/lists/*

# install opencv with ffmpeg
RUN git clone https://github.com/opencv/opencv.git /opencv && \
    git clone https://github.com/opencv/opencv_contrib.git /opencv_contrib

WORKDIR /opencv/
RUN git checkout 4.11.0
WORKDIR /opencv/build

RUN cmake -D CMAKE_BUILD_TYPE=Release \
      -D CMAKE_INSTALL_PREFIX=/usr/local \
      -D WITH_FFMPEG=ON \
      -D BUILD_opencv_python3=ON \
      -D OPENCV_GENERATE_PKGCONFIG=ON \
      -D WITH_CUDA=OFF \
      ..

RUN make -j$(nproc) && \
    make install && \
    ldconfig

# Copy requirements.txt into the container
COPY requirements.txt .

# Install Python dependencies
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt 

# Set working directory
WORKDIR /workspace
