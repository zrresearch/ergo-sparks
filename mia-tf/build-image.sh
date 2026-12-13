#!/bin/bash
# Build Mia's Ergo TensorFold image on spark-dell3 exactly as her scripts/prepare.sh prepare_image() does (same build args,
# tag tensorfold-ergo-spark:<PATCHES_HASH>), as user, recipe @c488d86. Prints BUILD DONE / BUILD FAILED.
set -uo pipefail
ssh -o BatchMode=yes spark-dell3 'cd ~/mia-ergo/recipe && git rev-parse HEAD && source scripts/config.sh && source scripts/nodes.sh && resolve_image && echo "IMAGE=$IMAGE" && \
  docker build -f docker/Dockerfile --build-arg TF_REPO=$TF_REPO --build-arg TF_REF=$TF_REF --build-arg ZIG_VERSION=$ZIG_VERSION \
  --build-arg ZIG_SHA256=$ZIG_SHA256 --build-arg SM=$SM --build-arg ZIG_CPU=$ZIG_CPU --build-arg ERGO_MCG=$ERGO_MCG \
  --build-arg PATCHES_HASH=$PATCHES_HASH -t $IMAGE . > ~/mia-ergo/build.log 2>&1; rc=$?; tail -25 ~/mia-ergo/build.log; \
  [ $rc = 0 ] && docker image inspect $IMAGE --format "{{.Id}} {{.Size}}" && docker run --rm --network none --user $(id -u):$(id -g) $IMAGE cat /opt/tensorfold/BUILD-INFO; exit $rc' \
  && echo "BUILD DONE $(date +%T)" || echo "BUILD FAILED $(date +%T)"
