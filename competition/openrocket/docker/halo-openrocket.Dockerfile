# Add Java and OpenRocket 24.12 to a Halo training or evaluation image, for live competition grading.
#
#   docker build -f docker/halo-openrocket.Dockerfile \
#     --build-arg BASE=public.ecr.aws/whitecircle/halo:hopper-1.3.0 -t halo-openrocket:hopper-1.3.0 .
#
# The environment finds OpenRocket through OPENROCKET_APP (the JAR) and the JVM through JAVA_HOME.
ARG BASE=public.ecr.aws/whitecircle/halo:hopper-1.3.0
FROM ${BASE}

ARG OPENROCKET_VERSION=24.12
# SHA-256 published with the official release asset OpenRocket-24.12.jar.
ARG OPENROCKET_SHA256=4959b72f52f5f607941e9722abbb7b7f0c4a38ebbbf84204a329db9f31c4f897

RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-17-jre-headless curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /opt/openrocket \
    && curl -fsSL -o /opt/openrocket/OpenRocket-${OPENROCKET_VERSION}.jar \
       https://github.com/openrocket/openrocket/releases/download/release-${OPENROCKET_VERSION}/OpenRocket-${OPENROCKET_VERSION}.jar \
    && echo "${OPENROCKET_SHA256}  /opt/openrocket/OpenRocket-${OPENROCKET_VERSION}.jar" | sha256sum -c - \
    && ln -s "$(dirname "$(dirname "$(readlink -f "$(which java)")")")" /opt/java

# orhelper drives OpenRocket through JPype; mcp is already part of Halo.
RUN pip install --no-cache-dir "orhelper==0.2.1"

ENV OPENROCKET_APP=/opt/openrocket/OpenRocket-24.12.jar \
    JAVA_HOME=/opt/java
