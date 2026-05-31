// Main coordination pipeline

class QualityClassifier {
    constructor(modelPath, classesPath) {
        this.modelPath = modelPath;
        this.classesPath = classesPath;
        this.model = null;
        this.classes = [];
    }

    async load() {
        this.model = await tf.loadGraphModel(this.modelPath);
        try {
            const res = await fetch(this.classesPath);
            this.classes = await res.json();
        } catch (e) {
            console.error("Failed to load classes.json", e);
        }
        console.log("Quality Classifier model loaded with classes:", this.classes);
    }

    async classifyCrop(cropCanvas) {
        if (!this.model) return null;
        
        const result = tf.tidy(() => {
            let img = tf.browser.fromPixels(cropCanvas);
            // CNN expects 128x128 according to our python script
            img = tf.image.resizeBilinear(img, [128, 128]);
            // CNN trained with rescale 1./255
            img = img.expandDims(0).toFloat().div(255.0);
            return this.model.execute(img);
        });

        const data = await result.data();
        tf.dispose(result);

        // classes: [fresh, rotten]
        return data; 
    }
}

async function startPipeline() {
    const webcamBtn = document.getElementById("webcam-btn");
    const video = document.getElementById("video");
    const overlay = document.getElementById("overlay");
    const ctx = overlay.getContext("2d");
    const cropCanvas = document.getElementById("crop-canvas");
    const cropCtx = cropCanvas.getContext("2d");
    const statusText = document.getElementById("status");
    const totalApplesEl = document.getElementById("total-apples");
    const freshApplesEl = document.getElementById("fresh-apples");
    const rottenApplesEl = document.getElementById("rotten-apples");
    const avgConfidenceEl = document.getElementById("avg-confidence");
    const detectionListEl = document.getElementById("detection-list");
    const eventHistory = [];
    const inferenceCounts = { total: 0, fresh: 0, rotten: 0 };

    // Initialize tools
    const yolo = new YoloDetector('models/yolov8n_web_model/model.json');
    const cnn = new QualityClassifier('models/apple_tfjs/model.json', 'models/apple_tfjs/classes.json');
    const tracker = new BoxTracker(15, 0.3);

    try {
        await yolo.load();
        await cnn.load();
        statusText.innerText = "Models Loaded! Please start your webcam.";
        webcamBtn.disabled = false;
    } catch(err) {
        statusText.innerText = "Error loading models.";
        console.error(err);
        return;
    }

    webcamBtn.addEventListener('click', async () => {
        try {
            statusText.innerText = "Requesting webcam access...";
            webcamBtn.disabled = true;
            
            // Request Webcam Stream
            const stream = await navigator.mediaDevices.getUserMedia({
                video: { width: 640, height: 480, facingMode: "environment" },
                audio: false
            });
            video.srcObject = stream;
            
            // Wait for video to be ready before starting inference
            video.onloadedmetadata = () => {
                video.play();
                overlay.width = video.clientWidth;
                overlay.height = video.clientHeight;
                processFrame();
                statusText.innerText = "Running Inference on Webcam...";
            };
        } catch (err) {
            statusText.innerText = "Webcam error or permission denied.";
            console.error("Camera error:", err);
            webcamBtn.disabled = false;
        }
    });

    video.addEventListener("resize", () => {
        overlay.width = video.clientWidth;
        overlay.height = video.clientHeight;
    });

    async function processFrame() {
        if (video.paused || video.ended) {
            startBtn.disabled = false;
            statusText.innerText = "Video Ended.";
            return;
        }

        // 1. Detect
        let detections = await yolo.detect(video);
        
        // Filter for apples only (COCO class ID 47 is 'apple')
        detections = detections.filter(d => d.classId === 47);
        
        // 2. Track
        const trackedObjects = tracker.update(detections);
        
        ctx.clearRect(0, 0, overlay.width, overlay.height);

        // 3. Classify & Display
        let currentObjectCount = trackedObjects.length;
        let confidenceSum = 0;
        let confidentObjectCount = 0;

        for (let obj of trackedObjects) {
            const [x, y, w, h] = obj.box;
            
            // Draw crop onto hidden canvas
            cropCanvas.width = w;
            cropCanvas.height = h;
            cropCtx.drawImage(video, x, y, w, h, 0, 0, w, h);
            
            // Run CNN
            const probs = await cnn.classifyCrop(cropCanvas);
            
            // 4. Stable Quality Output
            obj.history.push(probs);
            if (obj.history.length > 20) obj.history.shift(); // Keep last 20 frames

            const numClasses = cnn.classes.length;
            const avgProbs = new Array(numClasses).fill(0);
            for (let p of obj.history) {
                for(let i=0; i<numClasses; i++) avgProbs[i] += p[i];
            }
            
            let maxProb = 0;
            let topIndex = 0;
            for(let i=0; i<numClasses; i++) {
                avgProbs[i] /= obj.history.length;
                if(avgProbs[i] > maxProb) {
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

            // Draw bounding box
            const dispX = x * (overlay.width / video.videoWidth);
            const dispY = y * (overlay.height / video.videoHeight);
            const dispW = w * (overlay.width / video.videoWidth);
            const dispH = h * (overlay.height / video.videoHeight);

            ctx.strokeStyle = color;
            ctx.lineWidth = 3;
            ctx.strokeRect(dispX, dispY, dispW, dispH);

            // Draw label
            ctx.fillStyle = color;
            ctx.font = "18px Arial";
            ctx.fillText(`ID: ${obj.id} | ${label}`, dispX, dispY - 5);
        }

        const averageConfidence = confidentObjectCount > 0 ? Math.round((confidenceSum / confidentObjectCount) * 100) : 0;
        totalApplesEl.innerText = inferenceCounts.total;
        freshApplesEl.innerText = inferenceCounts.fresh;
        rottenApplesEl.innerText = inferenceCounts.rotten;
        avgConfidenceEl.innerText = `${averageConfidence}%`;

        if (eventHistory.length === 0) {
            detectionListEl.innerHTML = '<li>No detections yet.</li>';
        } else {
            detectionListEl.innerHTML = eventHistory.map(item => `<li>${item}</li>`).join('');
        }

        requestAnimationFrame(processFrame);
    }
}

// Start
window.onload = () => {
    startPipeline();
};