FROM ubuntu:22.04

ARG BUILD_JOBS=4
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# Ubuntu 22.04's CMake is older than the version required by SyCCL. Use the
# upstream CMake release and SCIP's official Jammy amd64 package.
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      build-essential ca-certificates curl libgmp-dev libmpfr-dev \
 && curl -fsSL --retry 3 \
      https://github.com/Kitware/CMake/releases/download/v3.28.3/cmake-3.28.3-linux-x86_64.tar.gz \
      -o /tmp/cmake.tar.gz \
 && echo '804d231460ab3c8b556a42d2660af4ac7a0e21c98a7f8ee3318a74b4a9a187a6  /tmp/cmake.tar.gz' | sha256sum -c - \
 && tar -xzf /tmp/cmake.tar.gz -C /usr/local --strip-components=1 \
 && curl -fsSL --retry 3 \
      https://github.com/scipopt/scip/releases/download/v10.0.1/scipoptsuite_10.0.1-1+jammy_amd64.deb \
      -o /tmp/scipoptsuite.deb \
 && echo 'e4fd9e526eff3bcc91556b61cb9b2c017789c388ce0288709c1e785a48016d88  /tmp/scipoptsuite.deb' | sha256sum -c - \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends /tmp/scipoptsuite.deb \
 && rm -f /tmp/cmake.tar.gz /tmp/scipoptsuite.deb \
 && rm -rf /var/lib/apt/lists/*

# Compile SCIPpp 1.2.0 against the same SCIP library that SyCCL will use.
RUN curl -fsSL --retry 3 \
      https://codeload.github.com/scipopt/SCIPpp/tar.gz/bb9f30ded869e587e48819585ced36e287b7c01f \
      -o /tmp/scippp.tar.gz \
 && echo '563ab142131b31f2b42de4ad2e803f8e25062f34df176c1f41a11c835f287d62  /tmp/scippp.tar.gz' | sha256sum -c - \
 && mkdir /tmp/scippp \
 && tar -xzf /tmp/scippp.tar.gz -C /tmp/scippp --strip-components=1 \
 && cmake -S /tmp/scippp -B /tmp/scippp/build \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr/local \
      -Dscip_DIR=/usr/lib/cmake/scip -Dscippp_version=1.2.0 \
 && cmake --build /tmp/scippp/build --parallel "$BUILD_JOBS" \
 && cmake --install /tmp/scippp/build \
 && rm -rf /tmp/scippp /tmp/scippp.tar.gz

ENV CARGO_HOME=/opt/cargo RUSTUP_HOME=/opt/rustup UV_PYTHON_INSTALL_DIR=/opt/uv-python
ENV PATH="/opt/llm-ccl/.artifact-tools/bin:/opt/cargo/bin:$PATH"
WORKDIR /opt/llm-ccl
COPY . .

RUN UV_PYTHON=3.13.9 UV_NO_CACHE=1 CARGO_BUILD_JOBS="$BUILD_JOBS" bash scripts/setup.sh \
 && cmake -S syccl -B syccl/build \
      -DSCIP_SUITE_DIR=/usr -DSCIP_PP_DIR=/usr/local \
      '-DCMAKE_PREFIX_PATH=/usr;/usr/local' \
 && cmake --build syccl/build --parallel "$BUILD_JOBS" \
 && chmod +x llm-ccl.sh scripts/repro/*.sh

# The image already contains the locked Python environment.
ENV UV_NO_SYNC=1 PYTHONDONTWRITEBYTECODE=1
CMD ["/bin/bash"]
