# WindNinja CLI (mass-conserving solver only) for generating reference outputs.
# WindNinja: USFS RMRS Missoula Fire Sciences Lab, https://github.com/firelab/windninja
# (public domain, 17 U.S.C. 105; outside contributions BSD-3-Clause).
# Build and use: see README.md in this directory.
FROM ubuntu:24.04
ARG WINDNINJA_COMMIT=121ca014f713a5001cc5bcba53f15ac1ae78cc88
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates git cmake build-essential pkg-config \
        libboost-program-options-dev libboost-date-time-dev libboost-test-dev \
        libgdal-dev libnetcdf-dev libshp-dev gdal-bin && \
    rm -rf /var/lib/apt/lists/*
RUN git clone https://github.com/firelab/windninja.git /opt/windninja && \
    cd /opt/windninja && git checkout ${WINDNINJA_COMMIT}
RUN mkdir -p /opt/windninja/build && cd /opt/windninja/build && \
    cmake -D SUPRESS_WARNINGS=ON -D NINJAFOAM=OFF -D NINJA_GUI=OFF \
          -D USE_VCPKG_MANIFEST=OFF -D PHONE_HOME_QUERIES=OFF \
          -D CMAKE_BUILD_TYPE=Release .. && \
    make -j8 && make install
ENV WINDNINJA_DATA=/opt/windninja/data
WORKDIR /work
ENTRYPOINT ["/usr/local/bin/WindNinja_cli"]
