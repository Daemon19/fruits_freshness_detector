// Basic IoU-based tracker for web execution
// Emulates ByteTrack's simpler aspects (tracking by IoU and maintaining IDs)

class BoxTracker {
    constructor(maxAge = 15, iouThreshold = 0.3) {
        this.nextID = 1;
        this.tracks = []; // Array of { id, box, age, history, labelFilter }
        this.maxAge = maxAge;
        this.iouThreshold = iouThreshold;
    }

    computeIoU(box1, box2) {
        const [x1, y1, w1, h1] = box1;
        const [x2, y2, w2, h2] = box2;

        const xA = Math.max(x1, x2);
        const yA = Math.max(y1, y2);
        const xB = Math.min(x1 + w1, x2 + w2);
        const yB = Math.min(y1 + h1, y2 + h2);

        const interArea = Math.max(0, xB - xA) * Math.max(0, yB - yA);
        const box1Area = w1 * h1;
        const box2Area = w2 * h2;
        const iou = interArea / parseFloat(box1Area + box2Area - interArea);
        return iou;
    }

    update(detections) {
        // detections = [ {box: [x,y,w,h], score: s}, ... ]
        // Returns the bounding boxes with assigned tracker ids
        
        // If no tracks, initialize
        if (this.tracks.length === 0) {
            for (let det of detections) {
                this.tracks.push(this.createNewTrack(det.box));
            }
            return this.tracks.map(t => ({ box: t.box, id: t.id, history: t.history }));
        }

        let assignedTracks = new Set();
        let unassignedDetections = [];
        let matchedTrakersReturn = [];

        // Greedy matching
        for (let i = 0; i < detections.length; i++) {
            let det = detections[i];
            let bestIoU = 0;
            let bestTrackIdx = -1;

            for (let j = 0; j < this.tracks.length; j++) {
                if (assignedTracks.has(j)) continue;
                
                let iou = this.computeIoU(det.box, this.tracks[j].box);
                if (iou > bestIoU) {
                    bestIoU = iou;
                    bestTrackIdx = j;
                }
            }

            if (bestIoU >= this.iouThreshold) {
                assignedTracks.add(bestTrackIdx);
                this.tracks[bestTrackIdx].box = det.box;
                this.tracks[bestTrackIdx].age = 0; // reset age
                matchedTrakersReturn.push(this.tracks[bestTrackIdx]);
            } else {
                unassignedDetections.push(det);
            }
        }

        // Increase age for unassigned tracks
        for (let j = 0; j < this.tracks.length; j++) {
            if (!assignedTracks.has(j)) {
                this.tracks[j].age++;
            }
        }

        // Start new tracks
        for (let det of unassignedDetections) {
            const newTrack = this.createNewTrack(det.box);
            this.tracks.push(newTrack);
            matchedTrakersReturn.push(newTrack);
        }

        // Remove dead tracks
        this.tracks = this.tracks.filter(t => t.age <= this.maxAge);

        return matchedTrakersReturn.map(t => ({
            box: t.box,
            id: t.id,
            history: t.history // Reference out so the pipeline can add classification results
        }));
    }

    createNewTrack(box) {
        return {
            id: this.nextID++,
            box: box,
            age: 0,
            history: [] // store past classification states for stability
        };
    }
}