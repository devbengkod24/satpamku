#!/bin/sh
set -eu

SAMPLE="/samples/demo_cctv.mp4"
LIVE_URL="${LIVE_HLS_URL:-}"
mkdir -p /samples

if [ ! -f "$SAMPLE" ]; then
  echo "[rtsp-feeder] Generating fallback 640x360 H.264 sample clip at $SAMPLE..."
  ffmpeg -hide_banner -loglevel error -y \
    -f lavfi -i "testsrc2=size=640x360:rate=15:duration=10" \
    -c:v libx264 -preset ultrafast -tune zerolatency -pix_fmt yuv420p -g 15 \
    "$SAMPLE"
fi

echo "[rtsp-feeder] Waiting for MediaMTX RTSP port..."
sleep 2

# Publish C-202 directly from live Semarang CCTV HLS with auto-reconnect and local backup fallback.
publish_live_with_fallback() {
  target_path="$1"
  while true; do
    if [ -n "$LIVE_URL" ]; then
      echo "[rtsp-feeder] Streaming LIVE Semarang HLS -> rtsp://mediamtx:8554/$target_path"
      ffmpeg -hide_banner -loglevel error \
        -headers "Referer: https://pantausemar.semarangkota.go.id/\r\n" \
        -reconnect 1 -reconnect_streamed 1 -reconnect_delay_max 2 \
        -i "$LIVE_URL" \
        -c copy -an -f rtsp -rtsp_transport tcp "rtsp://mediamtx:8554/$target_path" || true
      echo "[rtsp-feeder] Live HLS interrupted; reconnecting in 2s (fallback clip active if unreachable)..."
    fi
    ffmpeg -hide_banner -loglevel error \
      -re -stream_loop 1 -i "$SAMPLE" \
      -c copy -an -f rtsp -rtsp_transport tcp "rtsp://mediamtx:8554/$target_path" || true
    sleep 1
  done
}

publish_loop_file() {
  target_path="$1"
  while true; do
    ffmpeg -hide_banner -loglevel error \
      -re -stream_loop -1 -i "$SAMPLE" \
      -c copy -an -f rtsp -rtsp_transport tcp "rtsp://mediamtx:8554/$target_path" || true
    sleep 1
  done
}

publish_live_with_fallback "cam-c-202" &

PATHS="cam-c-101 cam-c-201 cam-c-301 cam-c-405 cam-c-406 cam-demo"
for p in $PATHS; do
  echo "[rtsp-feeder] Publishing Semarang CCTV backup loop -> rtsp://mediamtx:8554/$p (-c copy)"
  publish_loop_file "$p" &
done

wait
