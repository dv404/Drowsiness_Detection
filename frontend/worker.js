// No frames are queued. The page transfers the next frame only after a result.
let detector;
self.onmessage = async ({ data }) => {
  try {
    if (!data.frame) {
      const { FaceLandmarker, FilesetResolver } = await import("./vendor/vision.mjs");
      const wasm = await FilesetResolver.forVisionTasks(
        new URL("./vendor/wasm", self.location.href).href,
      );
      detector = await FaceLandmarker.createFromOptions(wasm, {
        baseOptions: {
          modelAssetPath: new URL("./vendor/face_landmarker.task", self.location.href).href,
          delegate: "CPU",
        },
        runningMode: "VIDEO",
        numFaces: 2,
        minFaceDetectionConfidence: 0.65,
        minFacePresenceConfidence: 0.65,
        minTrackingConfidence: 0.6,
      });
      postMessage({ ready: true });
      return;
    }
    const { faceLandmarks } = detector.detectForVideo(data.frame, data.time);
    postMessage({ time: data.time, faces: faceLandmarks });
  } catch (e) {
    postMessage({ error: e.message });
  } finally {
    data.frame?.close();
  }
};
