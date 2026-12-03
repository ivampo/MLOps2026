ARG BASE_IMAGE
FROM busybox:1.37.0-musl AS probe
FROM ${BASE_IMAGE}
COPY --from=probe /bin/busybox /busybox
