// Main coordination pipeline

class QualityClassifier {
    constructor(modelPath, classesPath) {
        this.modelPath = modelPath;
        this.classesPath = classesPath;
        this.session = null;
        this.classes = [];
        this.inputName = "input";
        this.outputName = "dense_1";
    }

    async load() {
        ort.env.wasm.wasmPaths =
            "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";

        this.session = await ort.InferenceSession.create(this.modelPath, {
            executionProviders: ["wasm"]
        });

        const inputNames = this.session.inputNames;
        const outputNames = this.session.outputNames;
        if (inputNames.length > 0) this.inputName = inputNames[0];
        if (outputNames.length > 0) this.outputName = outputNames[0];

        try {
            const res = await fetch(this.classesPath);
            this.classes = await res.json();
        } catch (e) {
            console.error("Failed to load classes.json", e);
        }
        console.log("Quality Classifier model loaded with classes:", this.classes);

        const warmup = new ort.Tensor(
            "float32",
            new Float32Array(128 * 128 * 3),
            [1, 128, 128, 3]
        );
        const warmupResult = await this.session.run({ [this.inputName]: warmup });
        warmupResult[this.outputName].dispose();
    }

    async classifyCrop(cropCanvas) {
        if (!this.session) return null;
        if (cropCanvas.width < 1 || cropCanvas.height < 1) return null;

        const ctx = cropCanvas.getContext("2d", { willReadFrequently: true });
        const { data } = ctx.getImageData(0, 0, 128, 128);
        const input = new Float32Array(128 * 128 * 3);

        for (let i = 0; i < 128 * 128; i++) {
            const offset = i * 4;
            input[i * 3] = data[offset] / 255;
            input[i * 3 + 1] = data[offset + 1] / 255;
            input[i * 3 + 2] = data[offset + 2] / 255;
        }

        try {
            const tensor = new ort.Tensor("float32", input, [1, 128, 128, 3]);
            const result = await this.session.run({ [this.inputName]: tensor });
            return Array.from(result[this.outputName].data);
        } catch (e) {
            console.error("Classification failed:", e);
            return null;
        }
    }
}

async function startPipeline() {
    const webcamBtn = document.getElementById("webcam-btn");
    const video = document.getElementById("video");
    const overlay = document.getElementById("overlay");
    const videoFrame = document.getElementById("video-frame");
    const ctx = overlay.getContext("2d");
    const cropCanvas = document.getElementById("crop-canvas");
    const cropCtx = cropCanvas.getContext("2d", { willReadFrequently: true });
    const statusText = document.getElementById("status");
    const totalApplesEl = document.getElementById("total-apples");
    const freshApplesEl = document.getElementById("fresh-apples");
    const rottenApplesEl = document.getElementById("rotten-apples");
    const avgConfidenceEl = document.getElementById("avg-confidence");
    const detectionListEl = document.getElementById("detection-list");
    const eventHistory = [];
    const inferenceCounts = { total: 0, fresh: 0, rotten: 0 };

    const isMobile = window.matchMedia("(max-width: 768px), (pointer: coarse)").matches;
    const frameSkip = isMobile ? 2 : 1;
    let frameCount = 0;
    let cameraStream = null;

    video.setAttribute("playsinline", "");
    video.setAttribute("webkit-playsinline", "");

    const yolo = new YoloDetector("models/yolov8n_web_model/model.json");
    const cnn = new QualityClassifier(
        "models/apple_quality.onnx",
        "models/apple_tfjs/classes.json"
    );
    const tracker = new BoxTracker(15, 0.3);

    function syncOverlaySize() {
        const w = video.clientWidth;
        const h = video.clientHeight;
        if (w < 1 || h < 1) return;
        overlay.width = w;
        overlay.height = h;
    }

    function toDisplayBox(box) {
        const scaleX = overlay.width / video.videoWidth;
        const scaleY = overlay.height / video.videoHeight;
        const [x, y, w, h] = box;
        return [x * scaleX, y * scaleY, w * scaleX, h * scaleY];
    }

    async function requestCameraStream() {
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            throw new Error("Camera not supported in this browser.");
        }

        const attempts = [
            {
                video: {
                    facingMode: { ideal: "environment" },
                    width: { ideal: 1280 },
                    height: { ideal: 720 }
                },
                audio: false
            },
            {
                video: { facingMode: { ideal: "environment" } },
                audio: false
            },
            { video: true, audio: false }
        ];

        let lastError;
        for (const constraints of attempts) {
            try {
                return await navigator.mediaDevices.getUserMedia(constraints);
            } catch (err) {
                lastError = err;
            }
        }
        throw lastError;
    }

    function stopCamera() {
        if (cameraStream) {
            cameraStream.getTracks().forEach(track => track.stop());
            cameraStream = null;
        }
        video.srcObject = null;
    }

    try {
        await tf.setBackend("webgl");
        await tf.ready();
        await yolo.load();
        await cnn.load();
    } catch (err) {
        statusText.innerText = "Error loading models.";
        console.error(err);
        return;
    }

    statusText.innerText = isMobile
        ? "Ready. Tap to start the camera."
        : "Models Loaded! Please start your webcam.";
    webcamBtn.disabled = false;
    webcamBtn.innerText = isMobile ? "Start Camera" : "Start Webcam";

    if (videoFrame && typeof ResizeObserver !== "undefined") {
        const resizeObserver = new ResizeObserver(() => syncOverlaySize());
        resizeObserver.observe(videoFrame);
    }
    window.addEventListener("orientationchange", () => {
        setTimeout(syncOverlaySize, 250);
    });

    webcamBtn.addEventListener("click", async () => {
        try {
            statusText.innerText = "Requesting camera access...";
            webcamBtn.disabled = true;

            stopCamera();
            cameraStream = await requestCameraStream();
            video.srcObject = cameraStream;

            video.onloadedmetadata = () => {
                video.play().catch(console.error);
                syncOverlaySize();
                frameCount = 0;
                processFrame();
                statusText.innerText = "Scanning for apples...";
            };
        } catch (err) {
            statusText.innerText = isMobile
                ? "Camera blocked or unavailable. Use HTTPS and allow camera access."
                : "Webcam error or permission denied.";
            console.error("Camera error:", err);
            webcamBtn.disabled = false;
        }
    });

    document.addEventListener("visibilitychange", () => {
        if (document.hidden && cameraStream) {
            cameraStream.getTracks().forEach(track => { track.enabled = false; });
        } else if (cameraStream) {
            cameraStream.getTracks().forEach(track => { track.enabled = true; });
        }
    });

    async function processFrame() {
        if (video.paused || video.ended || !cameraStream) {
            webcamBtn.disabled = false;
            statusText.innerText = "Camera stopped.";
            return;
        }

        frameCount += 1;
        if (frameCount % frameSkip !== 0) {
            requestAnimationFrame(processFrame);
            return;
        }

        syncOverlaySize();

        let detections = await yolo.detect(video);
        detections = detections.filter(d => d.classId === 47);

        const trackedObjects = tracker.update(detections);

        ctx.clearRect(0, 0, overlay.width, overlay.height);

        let confidenceSum = 0;
        let confidentObjectCount = 0;
        const labelFontSize = Math.max(12, Math.round(overlay.width / 28));
        const boxLineWidth = Math.max(2, Math.round(overlay.width / 180));

        for (let obj of trackedObjects) {
            const [x, y, w, h] = obj.box;
            if (w < 1 || h < 1) continue;

            const srcX = Math.max(0, Math.floor(x));
            const srcY = Math.max(0, Math.floor(y));
            const srcW = Math.min(Math.ceil(w), video.videoWidth - srcX);
            const srcH = Math.min(Math.ceil(h), video.videoHeight - srcY);
            if (srcW < 1 || srcH < 1) continue;

            cropCtx.clearRect(0, 0, 128, 128);
            cropCtx.drawImage(video, srcX, srcY, srcW, srcH, 0, 0, 128, 128);

            const probs = await cnn.classifyCrop(cropCanvas);
            if (!probs) continue;

            obj.history.push(probs);
            if (obj.history.length > 20) obj.history.shift();

            const numClasses = cnn.classes.length;
            const avgProbs = new Array(numClasses).fill(0);
            for (let p of obj.history) {
                for (let i = 0; i < numClasses; i++) avgProbs[i] += p[i];
            }

            let maxProb = 0;
            let topIndex = 0;
            for (let i = 0; i < numClasses; i++) {
                avgProbs[i] /= obj.history.length;
                if (avgProbs[i] > maxProb) {
                    maxProb = avgProbs[i];
                    topIndex = i;
                }
            }

            const rawLabel = cnn.classes[topIndex] || "Unknown";
            const isFresh = rawLabel.toLowerCase().includes("fresh");
            const condition = rawLabel !== "Unknown" ? (isFresh ? "Fresh" : "Rotten") : "Unknown";
            const label = condition === "Unknown" ? "Unknown Apple" : `${condition} Apple`;
            const color = condition === "Fresh" ? "#00FF00" : condition === "Rotten" ? "#FF0000" : "#999";

            if (condition !== "Unknown") {
                if (obj.counted && obj.label && obj.label !== condition) {
                    if (obj.label === "Fresh") inferenceCounts.fresh -= 1;
                    if (obj.label === "Rotten") inferenceCounts.rotten -= 1;
                    if (condition === "Fresh") inferenceCounts.fresh += 1;
                    if (condition === "Rotten") inferenceCounts.rotten += 1;
                }

                if (!obj.counted) {
                    inferenceCounts.total += 1;
                    if (condition === "Fresh") inferenceCounts.fresh += 1;
                    if (condition === "Rotten") inferenceCounts.rotten += 1;
                    obj.counted = true;
                    eventHistory.unshift(`${new Date().toLocaleTimeString()}: ${label} confirmed`);
                    if (eventHistory.length > 6) eventHistory.pop();
                }

                obj.label = condition;
                confidenceSum += maxProb;
                confidentObjectCount += 1;
            }

            const [dispX, dispY, dispW, dispH] = toDisplayBox(obj.box);

            ctx.strokeStyle = color;
            ctx.lineWidth = boxLineWidth;
            ctx.strokeRect(dispX, dispY, dispW, dispH);

            ctx.fillStyle = color;
            ctx.font = `600 ${labelFontSize}px system-ui, sans-serif`;
            const labelY = Math.max(labelFontSize + 4, dispY - 6);
            ctx.fillText(`ID: ${obj.id} | ${label}`, dispX, labelY);
        }

        const averageConfidence = confidentObjectCount > 0 ? Math.round((confidenceSum / confidentObjectCount) * 100) : 0;
        totalApplesEl.innerText = inferenceCounts.total;
        freshApplesEl.innerText = inferenceCounts.fresh;
        rottenApplesEl.innerText = inferenceCounts.rotten;
        avgConfidenceEl.innerText = `${averageConfidence}%`;

        if (eventHistory.length === 0) {
            detectionListEl.innerHTML = "<li>No detections yet.</li>";
        } else {
            detectionListEl.innerHTML = eventHistory.map(item => `<li>${item}</li>`).join("");
        }

        requestAnimationFrame(processFrame);
    }
}

window.onload = () => {
    startPipeline();
};
