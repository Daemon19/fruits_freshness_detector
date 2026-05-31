class YoloDetector {
    constructor(modelPath) {
        this.modelPath = modelPath;
        this.model = null;
    }

    async load() {
        this.model = await tf.loadGraphModel(this.modelPath);
        // warmup
        const dummy = tf.zeros([1, 640, 640, 3]);
        const res = this.model.execute(dummy);
        await res.data();
        tf.dispose([dummy, res]);
        console.log("YOLOv8 model loaded.");
    }

    async detect(videoEl) {
        if (!this.model) return [];

        const [t, width, height] = tf.tidy(() => {
            let img = tf.browser.fromPixels(videoEl);
            const w = img.shape[1];
            const h = img.shape[0];
            
            // resize to 640x640 as expected by yolov8n
            let resized = tf.image.resizeBilinear(img, [640, 640]);
            let expanded = resized.expandDims(0).toFloat().div(255.0);
            return [expanded, w, h];
        });

    const output = this.model.execute(t); 
    let detections = [];
        const boxes = [];
        const scores = [];
        const classIds = [];
        
        const outData = await output.data();
        const numClasses = 80;
        const numAnchors = 8400; // usually 8400 for 640x640
        const outShape = output.shape; // [1, 84, 8400]
        
        // Output from yolov8 is [batch, boxData, anchors]
        // boxData format: x_center, y_center, width, height, cls0, cls1, ... cls79

        for (let i = 0; i < numAnchors; i++) {
            let maxClassScore = 0;
            let maxClassId = -1;
            
            // Find max score among all 80 COCO classes to act as an agnostic object detector
            for (let c = 0; c < numClasses; c++) {
                const score = outData[(4 + c) * numAnchors + i];
                if (score > maxClassScore) {
                    maxClassScore = score;
                    maxClassId = c;
                }
            }
            
            if (maxClassScore > 0.25) { // Confidence threshold
                const xc = outData[0 * numAnchors + i];
                const yc = outData[1 * numAnchors + i];
                const w = outData[2 * numAnchors + i];
                const h = outData[3 * numAnchors + i];
                
                // Convert back from 640x640 scale to original video scale
                const x1 = ((xc - w / 2) / 640) * width;
                const y1 = ((yc - h / 2) / 640) * height;
                const boxW = (w / 640) * width;
                const boxH = (h / 640) * height;
                
                boxes.push([y1, x1, y1 + boxH, x1 + boxW]); // tf.image.nonMaxSuppression expects [y1, x1, y2, x2]
                scores.push(maxClassScore);
                classIds.push(maxClassId);
            }
        }
        
        tf.dispose([t, output]);

        if (boxes.length > 0) {
            const boxesTensor = tf.tensor2d(boxes);
            const scoresTensor = tf.tensor1d(scores);
            // NMS
            const nmsIdx = await tf.image.nonMaxSuppressionAsync(boxesTensor, scoresTensor, 50, 0.45, 0.25);
            const nmsIdxArray = await nmsIdx.data();
            
            for (let i = 0; i < nmsIdxArray.length; i++) {
                const idx = nmsIdxArray[i];
                const [y1, x1, y2, x2] = boxes[idx];
                detections.push({
                    box: [x1, y1, x2 - x1, y2 - y1], // [x, y, w, h] format for tracking
                    score: scores[idx],
                    classId: classIds[idx] // Include class ID
                });
            }
            
            tf.dispose([boxesTensor, scoresTensor, nmsIdx]);
        }

        return detections;
    }
}